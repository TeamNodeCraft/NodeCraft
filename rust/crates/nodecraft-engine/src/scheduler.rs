//! Dependency-level parallel scheduler for owned node tasks.
//!
//! Callers build tasks after collecting their inputs; a task owns all data it
//! mutates and returns a typed result. The scheduler runs all tasks in a level
//! together on the kernel pool, then advances to dependents.

use crate::kernel_pool::{KernelPool, RevisionToken};
use nodecraft_solidcore::ScxSession as Kernel;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub type TaskJob<T> = Box<dyn FnOnce(&mut Kernel) -> Result<T, String> + Send + 'static>;
pub type TaskBuilder<T> = Box<
    dyn FnOnce(&BTreeMap<String, Result<T, String>>) -> Result<TaskJob<T>, String> + Send + 'static,
>;

pub struct ScheduledTask<T> {
    pub id: String,
    pub dependencies: Vec<String>,
    pub seed: u64,
    /// Builds the owned kernel job after all dependencies have results. This is
    /// where typed inputs are collected from the flat-graph dependency map.
    pub build: TaskBuilder<T>,
}

impl<T> ScheduledTask<T> {
    pub fn new(
        id: impl Into<String>,
        dependencies: Vec<String>,
        seed: u64,
        build: impl FnOnce(&BTreeMap<String, Result<T, String>>) -> Result<TaskJob<T>, String>
        + Send
        + 'static,
    ) -> Self {
        Self { id: id.into(), dependencies, seed, build: Box::new(build) }
    }

    /// A task whose job needs no dependency values.
    pub fn leaf(
        id: impl Into<String>,
        seed: u64,
        job: impl FnOnce(&mut Kernel) -> Result<T, String> + Send + 'static,
    ) -> Self {
        let mut job = Some(job);
        Self::new(id, Vec::new(), seed, move |_| {
            Ok(Box::new(job.take().expect("leaf job used once")))
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ScheduleError {
    DuplicateId(String),
    MissingDependency { task: String, dependency: String },
    Cycle,
    WorkerStopped,
    Task(String),
    Cancelled,
}

impl std::fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(f, "duplicate scheduled task {id:?}"),
            Self::MissingDependency { task, dependency } => {
                write!(f, "task {task:?} depends on missing task {dependency:?}")
            }
            Self::Cycle => f.write_str("scheduled task graph has a cycle"),
            Self::WorkerStopped => f.write_str("kernel worker stopped during scheduling"),
            Self::Task(error) => write!(f, "scheduled task failed: {error}"),
            Self::Cancelled => f.write_str("scheduled task group was cancelled"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// Run tasks in dependency levels. Tasks in one level are submitted together;
/// their results are collected before dependents start.
pub fn run_levels<T: Send + 'static>(
    pool: &KernelPool,
    tasks: Vec<ScheduledTask<T>>,
    token: RevisionToken,
) -> Result<BTreeMap<String, Result<T, String>>, ScheduleError> {
    run_levels_with_limit(pool, tasks, token, usize::MAX)
}

/// Like [`run_levels`], but keeps at most `max_in_flight` jobs submitted at
/// once. This prevents a very wide level from flooding the pool/queue and is
/// the dispatch cap selected from the workload profile.
pub fn run_levels_with_limit<T: Send + 'static>(
    pool: &KernelPool,
    tasks: Vec<ScheduledTask<T>>,
    token: RevisionToken,
    max_in_flight: usize,
) -> Result<BTreeMap<String, Result<T, String>>, ScheduleError> {
    let mut by_id = BTreeMap::new();
    for task in tasks {
        let id = task.id.clone();
        if by_id.insert(id.clone(), task).is_some() {
            return Err(ScheduleError::DuplicateId(id));
        }
    }
    let ids: BTreeSet<String> = by_id.keys().cloned().collect();
    for task in by_id.values() {
        for dependency in &task.dependencies {
            if !ids.contains(dependency) {
                return Err(ScheduleError::MissingDependency {
                    task: task.id.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
    }
    // Validate acyclicity upfront so cycles fail before any job runs.
    let _ = dependency_levels(&by_id)?;
    let mut remaining_deps: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (id, task) in &by_id {
        // Deduplicate dependencies so a task listing the same dep twice decrements once.
        let unique_deps: BTreeSet<&String> = task.dependencies.iter().collect();
        remaining_deps.insert(id.clone(), unique_deps.len());
        for dep in unique_deps {
            dependents.entry(dep.clone()).or_default().push(id.clone());
        }
    }
    let mut ready: VecDeque<String> = remaining_deps
        .iter()
        .filter_map(|(id, &count)| (count == 0).then_some(id.clone()))
        .collect();

    let mut results = BTreeMap::new();
    let limit = max_in_flight.max(1);
    let (done_tx, done_rx) =
        std::sync::mpsc::channel::<(String, Result<Result<T, String>, String>)>();
    let mut in_flight = 0usize;

    let unlock_dependents = |completed: &str,
                             remaining_deps: &mut BTreeMap<String, usize>,
                             dependents: &BTreeMap<String, Vec<String>>,
                             ready: &mut VecDeque<String>| {
        if let Some(children) = dependents.get(completed) {
            for child in children {
                if let Some(count) = remaining_deps.get_mut(child) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        ready.push_back(child.clone());
                    }
                }
            }
        }
    };

    while !ready.is_empty() || in_flight > 0 {
        if token.is_cancelled() {
            return Err(ScheduleError::Cancelled);
        }
        while in_flight < limit {
            let Some(id) = ready.pop_front() else { break };
            let task = by_id.remove(&id).expect("ready task exists");
            let job = match (task.build)(&results) {
                Ok(job) => job,
                Err(error) => {
                    results.insert(id.clone(), Err(error));
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                }
            };
            if !pool.submit_tagged(task.seed, token.clone(), id, done_tx.clone(), job) {
                return Err(ScheduleError::WorkerStopped);
            }
            in_flight += 1;
        }
        if in_flight == 0 {
            continue;
        }
        let (id, result) = done_rx.recv().map_err(|_| ScheduleError::WorkerStopped)?;
        in_flight -= 1;
        let result = result.map_err(ScheduleError::Task)?;
        results.insert(id.clone(), result);
        unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
        if token.is_cancelled() {
            return Err(ScheduleError::Cancelled);
        }
    }
    Ok(results)
}

fn dependency_levels<T>(
    tasks: &BTreeMap<String, ScheduledTask<T>>,
) -> Result<Vec<Vec<String>>, ScheduleError> {
    fn depth<T>(
        id: &str,
        tasks: &BTreeMap<String, ScheduledTask<T>>,
        memo: &mut BTreeMap<String, usize>,
        visiting: &mut BTreeSet<String>,
    ) -> Result<usize, ScheduleError> {
        if let Some(depth) = memo.get(id) {
            return Ok(*depth);
        }
        if !visiting.insert(id.to_owned()) {
            return Err(ScheduleError::Cycle);
        }
        let mut task_depth = 0;
        if let Some(task) = tasks.get(id) {
            for dependency in &task.dependencies {
                task_depth = task_depth.max(1 + depth(dependency, tasks, memo, visiting)?);
            }
        }
        visiting.remove(id);
        memo.insert(id.to_owned(), task_depth);
        Ok(task_depth)
    }

    let mut memo = BTreeMap::new();
    let mut levels: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for id in tasks.keys() {
        let level = depth(id, tasks, &mut memo, &mut BTreeSet::new())?;
        levels.entry(level).or_default().push(id.clone());
    }
    Ok(levels.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn dependents_run_after_all_dependencies() {
        let pool = KernelPool::new(4);
        let order = Arc::new(Mutex::new(Vec::new()));
        let a_order = order.clone();
        let b_order = order.clone();
        let c_order = order.clone();
        let tasks = vec![
            ScheduledTask::leaf("a", 1, move |_| {
                a_order.lock().unwrap().push("a");
                Ok(1u32)
            }),
            ScheduledTask::leaf("b", 2, move |_| {
                b_order.lock().unwrap().push("b");
                Ok(2u32)
            }),
            ScheduledTask::new("c", vec!["a".into(), "b".into()], 3, move |deps| {
                let a = deps.get("a").and_then(|result| result.as_ref().ok()).copied();
                let b = deps.get("b").and_then(|result| result.as_ref().ok()).copied();
                let c_order = c_order.clone();
                Ok(Box::new(move |_| {
                    c_order.lock().unwrap().push("c");
                    Ok(a.unwrap_or_default() + b.unwrap_or_default() + 1)
                }))
            }),
        ];
        let results = run_levels(&pool, tasks, RevisionToken::new()).expect("schedule");
        assert_eq!(results["a"], Ok(1));
        assert_eq!(results["b"], Ok(2));
        assert_eq!(results["c"], Ok(4));
        assert_eq!(order.lock().unwrap().last().copied(), Some("c"));
    }

    #[test]
    fn dispatch_limit_bounds_concurrent_jobs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = KernelPool::new(2);
        let active = Arc::new(AtomicUsize::new(0));
        let maximum = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for index in 0..4 {
            let active = active.clone();
            let maximum = maximum.clone();
            tasks.push(ScheduledTask::leaf(index.to_string(), index, move |_| {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                maximum.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(15));
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(index as u32)
            }));
        }
        let results =
            run_levels_with_limit(&pool, tasks, RevisionToken::new(), 1).expect("schedule");
        assert_eq!(results.len(), 4);
        assert_eq!(maximum.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cancelled_schedule_does_not_dispatch_dependents() {
        let pool = KernelPool::new(2);
        let token = RevisionToken::new();
        token.cancel();
        let task = ScheduledTask::leaf("a", 1, |_| Ok(1u32));
        assert_eq!(run_levels(&pool, vec![task], token), Err(ScheduleError::Cancelled));
    }

    #[test]
    fn cycles_and_missing_dependencies_are_rejected() {
        let pool = KernelPool::new(1);
        let cycle = vec![
            ScheduledTask::new("a", vec!["b".into()], 1, |_| Ok(Box::new(|_| Ok(1u32)))),
            ScheduledTask::new("b", vec!["a".into()], 2, |_| Ok(Box::new(|_| Ok(2u32)))),
        ];
        assert_eq!(run_levels(&pool, cycle, RevisionToken::new()), Err(ScheduleError::Cycle));
        let missing =
            vec![ScheduledTask::new("a", vec!["nope".into()], 1, |_| Ok(Box::new(|_| Ok(1u32))))];
        assert!(matches!(
            run_levels(&pool, missing, RevisionToken::new()),
            Err(ScheduleError::MissingDependency { .. })
        ));
    }

    #[test]
    fn fast_tasks_do_not_stall_behind_a_slow_front_task() {
        let pool = KernelPool::new(2);
        let fast_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let slow_release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let slow_release_for_slow = slow_release.clone();
        let fast_done_for_c = fast_done.clone();
        let slow_release_for_c = slow_release.clone();

        // With limit=2, "a" (slow) and "b" (fast) start together. "c" depends on "b".
        // Without head-of-line blocking, "b" completes immediately, freeing a slot so
        // "c" starts and releases "a". With head-of-line blocking on "a", this would
        // deadlock (or time out).
        let tasks = vec![
            ScheduledTask::leaf("a", 1, move |_| {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while !slow_release_for_slow.load(std::sync::atomic::Ordering::Acquire) {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "slow front task blocked fast task and its dependent from dispatching"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Ok(1u32)
            }),
            ScheduledTask::leaf("b", 2, move |_| Ok(2u32)),
            ScheduledTask::new("c", vec!["b".into()], 3, move |_| {
                let fast_done = fast_done_for_c.clone();
                let slow_release = slow_release_for_c.clone();
                Ok(Box::new(move |_| {
                    fast_done.store(true, std::sync::atomic::Ordering::Release);
                    slow_release.store(true, std::sync::atomic::Ordering::Release);
                    Ok(3u32)
                }))
            }),
        ];
        let results =
            run_levels_with_limit(&pool, tasks, RevisionToken::new(), 2).expect("schedule");
        assert!(fast_done.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(results["a"], Ok(1));
        assert_eq!(results["b"], Ok(2));
        assert_eq!(results["c"], Ok(3));
    }
}
