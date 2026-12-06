use std::{
    collections::HashMap,
    fmt,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use axum::http::Method;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, info};

use crate::cfg::OperationSchedulerConfig;

const ENVD_PROCESS_START_PATH: &str = "/process.Process/Start";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperationKind {
    ProcessStart,
    Bypass,
}

fn classify_operation(method: &Method, path: &str) -> OperationKind {
    if *method == Method::POST && path == ENVD_PROCESS_START_PATH {
        OperationKind::ProcessStart
    } else {
        OperationKind::Bypass
    }
}

#[derive(Debug)]
pub(crate) struct SchedulerError {
    waited: Duration,
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "operation admission timed out after {:.1}s",
            self.waited.as_secs_f64()
        )
    }
}

impl std::error::Error for SchedulerError {}

#[derive(Debug, Clone, Copy)]
struct HostSample {
    available_memory_percent: Option<f64>,
    load_per_cpu: Option<f64>,
    cpu_pressure_percent: Option<f64>,
    memory_pressure_percent: Option<f64>,
    io_pressure_percent: Option<f64>,
}

impl HostSample {
    fn permits_start(self, config: &OperationSchedulerConfig) -> bool {
        let memory_ok = self
            .available_memory_percent
            .is_none_or(|available| available >= config.min_available_memory_percent);
        let load_ok = self
            .load_per_cpu
            .is_none_or(|load| load <= config.max_load_per_cpu);
        let pressure_ok = [
            self.cpu_pressure_percent,
            self.memory_pressure_percent,
            self.io_pressure_percent,
        ]
        .into_iter()
        .flatten()
        .all(|pressure| pressure <= config.max_pressure_some_percent);
        memory_ok && load_ok && pressure_ok
    }
}

trait HostProbe: Send + Sync {
    fn sample(&self) -> HostSample;
}

struct ProcHostProbe;

impl HostProbe for ProcHostProbe {
    fn sample(&self) -> HostSample {
        HostSample {
            available_memory_percent: read_available_memory_percent(),
            load_per_cpu: read_load_per_cpu(),
            cpu_pressure_percent: read_pressure_some_percent("/proc/pressure/cpu"),
            memory_pressure_percent: read_pressure_some_percent("/proc/pressure/memory"),
            io_pressure_percent: read_pressure_some_percent("/proc/pressure/io"),
        }
    }
}

fn read_available_memory_percent() -> Option<f64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_available_memory_percent(&contents)
}

fn parse_available_memory_percent(contents: &str) -> Option<f64> {
    let mut total_kib = None;
    let mut available_kib = None;
    let mut free_kib = None;
    for line in contents.lines() {
        let mut fields = line.split_whitespace();
        let key = fields.next()?;
        let value = fields.next()?.parse::<u64>().ok()?;
        match key {
            "MemTotal:" => total_kib = Some(value),
            "MemAvailable:" => available_kib = Some(value),
            "MemFree:" => free_kib = Some(value),
            _ => {}
        }
    }
    let total = total_kib?;
    if total == 0 {
        return None;
    }
    let available = available_kib.or(free_kib)?;
    Some(available as f64 * 100.0 / total as f64)
}

fn read_load_per_cpu() -> Option<f64> {
    let contents = std::fs::read_to_string("/proc/loadavg").ok()?;
    parse_load_per_cpu(&contents)
}

fn parse_load_per_cpu(contents: &str) -> Option<f64> {
    let load = contents.split_whitespace().next()?.parse::<f64>().ok()?;
    let cpus = std::thread::available_parallelism().ok()?.get() as f64;
    Some(load / cpus)
}

fn read_pressure_some_percent(path: &str) -> Option<f64> {
    let contents = std::fs::read_to_string(path).ok()?;
    parse_pressure_some_percent(&contents)
}

fn parse_pressure_some_percent(contents: &str) -> Option<f64> {
    let some_line = contents
        .lines()
        .find(|line| line.split_whitespace().next() == Some("some"))?;
    some_line
        .split_whitespace()
        .find_map(|field| field.strip_prefix("avg10="))
        .and_then(|value| value.parse().ok())
}

pub(crate) struct OperationScheduler {
    config: OperationSchedulerConfig,
    semaphore: Arc<Semaphore>,
    probe: Arc<dyn HostProbe>,
    active: AtomicUsize,
    queued: AtomicUsize,
    admitted_total: AtomicU64,
    sandbox_semaphores: Mutex<HashMap<String, Arc<Semaphore>>>,
}

impl fmt::Debug for OperationScheduler {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OperationScheduler")
            .field("config", &self.config)
            .field("active", &self.active.load(Ordering::Relaxed))
            .field("queued", &self.queued.load(Ordering::Relaxed))
            .field(
                "admitted_total",
                &self.admitted_total.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl OperationScheduler {
    pub(crate) fn new(config: OperationSchedulerConfig) -> Arc<Self> {
        Self::new_with_probe(config, Arc::new(ProcHostProbe))
    }

    fn new_with_probe(config: OperationSchedulerConfig, probe: Arc<dyn HostProbe>) -> Arc<Self> {
        let max_active = config.max_active_commands.max(1);
        metrics::describe_gauge!(
            "agentenv_operation_scheduler_active",
            "Number of admitted sandbox operations."
        );
        metrics::describe_gauge!(
            "agentenv_operation_scheduler_queued",
            "Number of sandbox operations waiting for admission."
        );
        metrics::describe_counter!(
            "agentenv_operation_scheduler_admitted_total",
            "Total sandbox operations admitted by the host scheduler."
        );
        metrics::describe_histogram!(
            "agentenv_operation_scheduler_wait_seconds",
            "Time spent waiting for sandbox operation admission."
        );
        metrics::describe_gauge!(
            "agentenv_host_memory_available_percent",
            "Host memory available percentage observed by the operation scheduler."
        );
        metrics::describe_gauge!(
            "agentenv_host_load_per_cpu",
            "Host one-minute load average normalized by available CPU count."
        );
        metrics::describe_gauge!(
            "agentenv_host_pressure_some_percent",
            "Host PSI some avg10 percentage observed by the operation scheduler."
        );
        info!(
            enabled = config.enabled,
            max_active_commands = max_active,
            queue_timeout_secs = config.queue_timeout_secs,
            min_available_memory_percent = config.min_available_memory_percent,
            max_load_per_cpu = config.max_load_per_cpu,
            max_pressure_some_percent = config.max_pressure_some_percent,
            "operation scheduler initialized"
        );
        metrics::gauge!("agentenv_operation_scheduler_active").set(0.0);
        metrics::gauge!("agentenv_operation_scheduler_queued").set(0.0);
        Arc::new(Self {
            config,
            semaphore: Arc::new(Semaphore::new(max_active as usize)),
            probe,
            active: AtomicUsize::new(0),
            queued: AtomicUsize::new(0),
            admitted_total: AtomicU64::new(0),
            sandbox_semaphores: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) async fn acquire(
        self: &Arc<Self>,
        method: &Method,
        path: &str,
        sandbox_id: Option<&str>,
    ) -> Result<OperationPermit, SchedulerError> {
        if !self.config.enabled || classify_operation(method, path) == OperationKind::Bypass {
            return Ok(OperationPermit::bypassed());
        }
        let Some(sandbox_id) = sandbox_id else {
            return Ok(OperationPermit::bypassed());
        };

        let started = Instant::now();
        let _queued = QueueGuard::new(Arc::clone(self));
        let timeout_duration = (self.config.queue_timeout_secs > 0)
            .then(|| Duration::from_secs(self.config.queue_timeout_secs));
        let poll_interval = Duration::from_millis(self.config.poll_interval_ms.max(10));
        let sandbox_semaphore = {
            let mut semaphores = self
                .sandbox_semaphores
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Arc::clone(
                semaphores
                    .entry(sandbox_id.to_string())
                    .or_insert_with(|| Arc::new(Semaphore::new(1))),
            )
        };
        let sandbox_permit =
            acquire_semaphore(sandbox_semaphore, started, timeout_duration).await?;

        loop {
            let permit =
                acquire_semaphore(Arc::clone(&self.semaphore), started, timeout_duration).await?;
            let sample = self.probe.sample();
            record_host_sample(sample);
            if sample.permits_start(&self.config) {
                let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
                self.admitted_total.fetch_add(1, Ordering::Relaxed);
                metrics::gauge!("agentenv_operation_scheduler_active").increment(1.0);
                metrics::counter!("agentenv_operation_scheduler_admitted_total").increment(1);
                metrics::histogram!("agentenv_operation_scheduler_wait_seconds")
                    .record(started.elapsed().as_secs_f64());
                debug!(
                    active,
                    wait_seconds = started.elapsed().as_secs_f64(),
                    "sandbox operation admitted"
                );
                return Ok(OperationPermit {
                    scheduler: Some(Arc::clone(self)),
                    _permit: Some(permit),
                    _sandbox_permit: Some(sandbox_permit),
                });
            }

            debug!(
                available_memory_percent = ?sample.available_memory_percent,
                load_per_cpu = ?sample.load_per_cpu,
                cpu_pressure_percent = ?sample.cpu_pressure_percent,
                memory_pressure_percent = ?sample.memory_pressure_percent,
                io_pressure_percent = ?sample.io_pressure_percent,
                retry_in_ms = poll_interval.as_millis(),
                "sandbox operation waiting for host backpressure to clear"
            );
            drop(permit);
            if let Some(timeout_duration) = timeout_duration {
                let remaining = timeout_duration.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    return Err(timeout_error(started));
                }
                tokio::time::sleep(poll_interval.min(remaining)).await;
            } else {
                tokio::time::sleep(poll_interval).await;
            }
        }
    }
}

async fn acquire_semaphore(
    semaphore: Arc<Semaphore>,
    started: Instant,
    timeout_duration: Option<Duration>,
) -> Result<OwnedSemaphorePermit, SchedulerError> {
    let permit = if let Some(timeout_duration) = timeout_duration {
        let remaining = timeout_duration.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(timeout_error(started));
        }
        tokio::time::timeout(remaining, semaphore.acquire_owned())
            .await
            .map_err(|_| timeout_error(started))?
            .map_err(|_| timeout_error(started))?
    } else {
        semaphore
            .acquire_owned()
            .await
            .map_err(|_| timeout_error(started))?
    };
    Ok(permit)
}

fn timeout_error(started: Instant) -> SchedulerError {
    SchedulerError {
        waited: started.elapsed(),
    }
}

fn record_host_sample(sample: HostSample) {
    if let Some(available) = sample.available_memory_percent {
        metrics::gauge!("agentenv_host_memory_available_percent").set(available);
    }
    if let Some(load) = sample.load_per_cpu {
        metrics::gauge!("agentenv_host_load_per_cpu").set(load);
    }
    for (resource, pressure) in [
        ("cpu", sample.cpu_pressure_percent),
        ("memory", sample.memory_pressure_percent),
        ("io", sample.io_pressure_percent),
    ] {
        if let Some(pressure) = pressure {
            metrics::gauge!(
                "agentenv_host_pressure_some_percent",
                "resource" => resource,
            )
            .set(pressure);
        }
    }
}

#[derive(Debug)]
pub(crate) struct OperationPermit {
    scheduler: Option<Arc<OperationScheduler>>,
    _permit: Option<OwnedSemaphorePermit>,
    _sandbox_permit: Option<OwnedSemaphorePermit>,
}

impl OperationPermit {
    fn bypassed() -> Self {
        Self {
            scheduler: None,
            _permit: None,
            _sandbox_permit: None,
        }
    }
}

impl Drop for OperationPermit {
    fn drop(&mut self) {
        let Some(scheduler) = self.scheduler.take() else {
            return;
        };
        let active = scheduler.active.fetch_sub(1, Ordering::Relaxed) - 1;
        metrics::gauge!("agentenv_operation_scheduler_active").decrement(1.0);
        debug!(active, "sandbox operation released");
    }
}

struct QueueGuard {
    scheduler: Arc<OperationScheduler>,
}

impl QueueGuard {
    fn new(scheduler: Arc<OperationScheduler>) -> Self {
        scheduler.queued.fetch_add(1, Ordering::Relaxed);
        metrics::gauge!("agentenv_operation_scheduler_queued").increment(1.0);
        Self { scheduler }
    }
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        let queued = self.scheduler.queued.fetch_sub(1, Ordering::Relaxed) - 1;
        metrics::gauge!("agentenv_operation_scheduler_queued").decrement(1.0);
        debug!(queued, "sandbox operation left admission queue");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    struct StaticProbe {
        healthy: AtomicBool,
    }

    impl StaticProbe {
        fn new(healthy: bool) -> Arc<Self> {
            Arc::new(Self {
                healthy: AtomicBool::new(healthy),
            })
        }
    }

    impl HostProbe for StaticProbe {
        fn sample(&self) -> HostSample {
            if self.healthy.load(Ordering::Relaxed) {
                HostSample {
                    available_memory_percent: Some(100.0),
                    load_per_cpu: Some(0.0),
                    cpu_pressure_percent: Some(0.0),
                    memory_pressure_percent: Some(0.0),
                    io_pressure_percent: Some(0.0),
                }
            } else {
                HostSample {
                    available_memory_percent: Some(1.0),
                    load_per_cpu: Some(100.0),
                    cpu_pressure_percent: Some(100.0),
                    memory_pressure_percent: Some(100.0),
                    io_pressure_percent: Some(100.0),
                }
            }
        }
    }

    fn config(max_active_commands: u32) -> OperationSchedulerConfig {
        OperationSchedulerConfig {
            enabled: true,
            max_active_commands,
            queue_timeout_secs: 2,
            poll_interval_ms: 10,
            min_available_memory_percent: 15.0,
            max_load_per_cpu: 2.0,
            max_pressure_some_percent: 50.0,
        }
    }

    #[test]
    fn schedules_only_process_start() {
        assert_eq!(
            classify_operation(&Method::POST, ENVD_PROCESS_START_PATH),
            OperationKind::ProcessStart
        );
        for (method, path) in [
            (Method::GET, ENVD_PROCESS_START_PATH),
            (Method::POST, "/process.Process/Connect"),
            (Method::POST, "/process.Process/SendSignal"),
            (Method::POST, "/process.Process/StreamInput"),
        ] {
            assert_eq!(classify_operation(&method, path), OperationKind::Bypass);
        }
    }

    #[tokio::test]
    async fn disabled_scheduler_is_pass_through() {
        let mut cfg = config(1);
        cfg.enabled = false;
        let scheduler = OperationScheduler::new_with_probe(cfg, StaticProbe::new(false));
        let _permit = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn capacity_holds_until_permit_drops() {
        let scheduler = OperationScheduler::new_with_probe(config(1), StaticProbe::new(true));
        let first = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
            .await
            .unwrap();
        let waiting_scheduler = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            waiting_scheduler
                .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-b"))
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished());
        drop(first);
        let second = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(second);
    }

    #[tokio::test]
    async fn serializes_operations_within_one_sandbox_but_not_across_sandboxes() {
        let scheduler = OperationScheduler::new_with_probe(config(2), StaticProbe::new(true));
        let first = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
            .await
            .unwrap();
        let waiting_scheduler = Arc::clone(&scheduler);
        let same_sandbox = tokio::spawn(async move {
            waiting_scheduler
                .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!same_sandbox.is_finished());

        let other_sandbox = tokio::time::timeout(
            Duration::from_millis(100),
            scheduler.acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-b")),
        )
        .await
        .unwrap()
        .unwrap();
        drop(other_sandbox);
        drop(first);

        let second = tokio::time::timeout(Duration::from_secs(1), same_sandbox)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(second);
    }

    #[tokio::test]
    async fn bypass_paths_do_not_consume_operation_slots() {
        let scheduler = OperationScheduler::new_with_probe(config(1), StaticProbe::new(true));
        let _first = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
            .await
            .unwrap();
        let bypass = tokio::time::timeout(
            Duration::from_millis(100),
            scheduler.acquire(
                &Method::POST,
                "/process.Process/SendSignal",
                Some("sandbox-a"),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        drop(bypass);
    }

    #[tokio::test]
    async fn queue_wait_times_out_when_capacity_stays_busy() {
        let mut cfg = config(1);
        cfg.queue_timeout_secs = 1;
        let scheduler = OperationScheduler::new_with_probe(cfg, StaticProbe::new(true));
        let _first = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
            .await
            .unwrap();
        let error = scheduler
            .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-b"))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("timed out"));
    }

    #[tokio::test]
    async fn host_backpressure_blocks_until_probe_recovers() {
        let probe = StaticProbe::new(false);
        let scheduler = OperationScheduler::new_with_probe(config(1), probe.clone());
        let waiting_scheduler = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            waiting_scheduler
                .acquire(&Method::POST, ENVD_PROCESS_START_PATH, Some("sandbox-a"))
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished());
        probe.healthy.store(true, Ordering::Relaxed);
        let permit = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(permit);
    }

    #[test]
    fn parses_meminfo_with_available_fallback() {
        let with_available = "MemTotal: 1000 kB\nMemFree: 100 kB\nMemAvailable: 400 kB\n";
        assert_eq!(parse_available_memory_percent(with_available), Some(40.0));
        let with_free = "MemTotal: 1000 kB\nMemFree: 100 kB\n";
        assert_eq!(parse_available_memory_percent(with_free), Some(10.0));
    }

    #[test]
    fn parses_pressure_some_avg10() {
        let pressure = "some avg10=12.50 avg60=3.00 avg300=1.00 total=123\nfull avg10=0.00\n";
        assert_eq!(parse_pressure_some_percent(pressure), Some(12.5));
    }
}
