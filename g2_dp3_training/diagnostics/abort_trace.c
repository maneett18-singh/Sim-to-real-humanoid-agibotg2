#define _GNU_SOURCE
#include <signal.h>
#include <execinfo.h>
#include <unistd.h>
static void trace(int sig) { void *frames[96]; int n=backtrace(frames,96); backtrace_symbols_fd(frames,n,2); _exit(128+sig); }
void install_trace(void) { signal(SIGABRT,trace); }
