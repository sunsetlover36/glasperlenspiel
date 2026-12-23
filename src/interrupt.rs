use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

static GLOBAL_FLAG: LazyLock<Arc<AtomicBool>> =
    LazyLock::new(|| Arc::new(AtomicBool::new(false)));

pub fn global_flag() -> Arc<AtomicBool> {
    GLOBAL_FLAG.clone()
}

pub fn install() {
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, handle_sigint as *const () as libc::sighandler_t);
    }
}

pub fn is_interrupted() -> bool {
    GLOBAL_FLAG.load(Ordering::Relaxed)
}

pub fn clear() {
    GLOBAL_FLAG.store(false, Ordering::Relaxed);
}

extern "C" fn handle_sigint(_sig: libc::c_int) {
    GLOBAL_FLAG.store(true, Ordering::SeqCst);
}
