/*
 * PiFmRds - FM/RDS transmitter for the Raspberry Pi
 *
 * RP1 backend for the Raspberry Pi 5.
 *
 * On the Pi 5, GPIO, clocks and DMA moved off the SoC into the RP1
 * southbridge, which sits behind PCIe. None of the BCM283x peripherals
 * that the classic PiFmRds code drives exist anymore, which is why it
 * fails with "Failed to map peripheral at 0xfe007000".
 *
 * This backend recreates the same trick with RP1 hardware:
 *
 *  - The carrier comes from the RP1's clk_gp0 generator, fed by pll_sys
 *    (200 MHz) through a fractional divider (16 integer + 16 fractional
 *    bits), output on GPIO4 (funcsel 0 = GPCLK0), same pin as before.
 *
 *  - Frequency modulation is done by rewriting the divider registers.
 *    The BCM code paced those writes with the DMA engine and the PWM
 *    FIFO; the RP1's DREQs are wired to its internal DMA controller,
 *    which the kernel owns, so instead a real-time thread pinned to one
 *    CPU core busy-waits on the monotonic clock and performs one write
 *    every 1/228000 s. The Pi 5 has cores to spare, and PCIe posted
 *    writes are cheap; the write itself does not add meaningful jitter.
 *
 * The divider resolution at ~100 MHz is about 763 Hz per fractional LSB,
 * about 6x finer than the 12-bit MASH divider of the BCM283x.
 *
 * Register layout comes from the Linux driver drivers/clk/clk-rp1.c and
 * the RP1 peripherals datasheet.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>

#include "rp1_fm.h"

#define RP1_CLOCKS_PHYS   0x1f00018000ULL
#define RP1_IOBANK0_PHYS  0x1f000d0000ULL
#define RP1_PADS0_PHYS    0x1f000f0000ULL

/* clocks block registers (byte offsets) */
#define GPCLK_OE_CTRL     0x00000
#define CLK_GP0_CTRL      0x00174
#define CLK_GP0_DIV_INT   0x00178
#define CLK_GP0_DIV_FRAC  0x0017c
#define CLK_GP0_SEL       0x00180

#define CLK_CTRL_ENABLE   (1u << 11)
#define CLK_CTRL_AUXSRC_MASK  (0x1fu << 5)
#define CLK_CTRL_AUXSRC_SHIFT 5

/* clk_gp0 aux parent 6 is pll_sys, fixed at 200 MHz */
#define AUXSRC_PLL_SYS    6
#define RP1_PLL_SYS_HZ    200000000.0

/* io_bank0 / pads_bank0, GPIO4 */
#define GPIO4_CTRL        (8*4 + 4)
#define FUNCSEL_MASK      0x1fu
#define FUNCSEL_GPCLK0    0
#define PAD_GPIO4         (0x04 + 4*4)
#define PAD_OD            (1u << 7)
#define PAD_IE            (1u << 6)
#define PAD_DRIVE_MASK    (3u << 4)
#define PAD_DRIVE_SHIFT   4       /* 0=2mA 1=4mA 2=8mA 3=12mA */
#define PAD_PUE           (1u << 3)
#define PAD_PDE           (1u << 2)
#define PAD_SLEWFAST      (1u << 0)

/* Matches the sample rate of the MPX generator in fm_mpx.c. */
#define SAMPLE_RATE       228000.0

/* One frequency sample = one 32-bit fixed-point divider (16.16). Deep
 * enough to ride out bursty real-time sources (e.g. audio piped from
 * arecord, which delivers whole periods at a time). */
#define RING_SIZE         65536    /* power of two, ~287 ms of samples */

static volatile uint32_t *clk_base, *io_base, *pads_base;

static struct {
    uint32_t ctrl, div_int, div_frac, oe, gpio_ctrl, pad;
    int valid;
} saved;

static double carrier_hz;
static double dval_to_hz;          /* deviation, in Hz per dval unit */
static uint32_t base_div_fp;       /* divider for the unmodulated carrier */

static uint32_t ring[RING_SIZE];
static volatile uint32_t ring_head; /* written by producer */
static volatile uint32_t ring_tail; /* written by the RT thread */

static pthread_t rt_thread;
static volatile int rt_run;
static int rt_started;
static double period_ns;
static volatile uint64_t underrun_count;
static volatile uint64_t resync_count;

static char saved_rt_runtime[32];
static int rt_runtime_saved;

static void *map_phys(uint64_t phys, size_t len)
{
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    void *v;

    if (fd < 0) {
        fprintf(stderr, "Failed to open /dev/mem (are you root?): %m.\n");
        return NULL;
    }
    v = mmap(NULL, len, PROT_READ|PROT_WRITE, MAP_SHARED, fd, phys);
    close(fd);
    if (v == MAP_FAILED) {
        fprintf(stderr, "Failed to map RP1 peripheral at 0x%llx: %m.\n",
                (unsigned long long) phys);
        return NULL;
    }
    return v;
}

static uint32_t reg_rd(volatile uint32_t *base, uint32_t off)
{
    return base[off/4];
}

static void reg_wr(volatile uint32_t *base, uint32_t off, uint32_t val)
{
    base[off/4] = val;
    __sync_synchronize();
}

/* Divider (16.16 fixed point) that produces freq_hz from pll_sys. */
static uint32_t div_fp_for(double freq_hz)
{
    double d = RP1_PLL_SYS_HZ / freq_hz * 65536.0;

    if (d < 65536.0) d = 65536.0;               /* divider >= 1 */
    if (d > 4294967295.0) d = 4294967295.0;
    return (uint32_t) llround(d);
}

int rp1_fm_setup(uint32_t carrier_freq, int drive_ma)
{
    uint32_t drive_bits;

    switch (drive_ma) {
    case 2:  drive_bits = 0; break;
    case 4:  drive_bits = 1; break;
    case 8:  drive_bits = 2; break;
    case 12: drive_bits = 3; break;
    default:
        fprintf(stderr, "Invalid drive strength %d mA (use 2, 4, 8 or 12).\n",
                drive_ma);
        return -1;
    }

    clk_base  = map_phys(RP1_CLOCKS_PHYS,  0x1000);
    io_base   = map_phys(RP1_IOBANK0_PHYS, 0x1000);
    pads_base = map_phys(RP1_PADS0_PHYS,   0x1000);
    if (!clk_base || !io_base || !pads_base) return -1;

    saved.ctrl      = reg_rd(clk_base, CLK_GP0_CTRL);
    saved.div_int   = reg_rd(clk_base, CLK_GP0_DIV_INT);
    saved.div_frac  = reg_rd(clk_base, CLK_GP0_DIV_FRAC);
    saved.oe        = reg_rd(clk_base, GPCLK_OE_CTRL);
    saved.gpio_ctrl = reg_rd(io_base, GPIO4_CTRL);
    saved.pad       = reg_rd(pads_base, PAD_GPIO4);
    saved.valid     = 1;

    carrier_hz = carrier_freq;
    /* Same deviation per dval unit as the original code on Pi 0/1/2/3:
     * one 12-bit fractional LSB of a 500 MHz PLL divider. */
    dval_to_hz = carrier_hz * carrier_hz / (4096.0 * 500e6);
    base_div_fp = div_fp_for(carrier_hz);

    /* Near an integer divider ratio (200/2 = 100.0 MHz) modulation makes
     * DIV_INT flip back and forth; the two registers cannot be written
     * atomically, so each flip causes a tiny glitch. */
    double to_boundary = fabs(RP1_PLL_SYS_HZ / llround(RP1_PLL_SYS_HZ / carrier_hz)
                              - carrier_hz);
    if (to_boundary < 300e3) {
        printf("Warning: %.1f MHz is close to an integer division of the "
               "200 MHz PLL; expect slightly higher noise. Consider moving "
               "300 kHz away.\n", carrier_hz / 1e6);
    }

    /* Program clk_gp0: disabled, divider, parent pll_sys, then enable. */
    uint32_t ctrl = saved.ctrl & ~CLK_CTRL_ENABLE;
    reg_wr(clk_base, CLK_GP0_CTRL, ctrl);
    reg_wr(clk_base, CLK_GP0_DIV_INT, base_div_fp >> 16);
    reg_wr(clk_base, CLK_GP0_DIV_FRAC, base_div_fp << 16);
    ctrl = (ctrl & ~CLK_CTRL_AUXSRC_MASK) |
           (AUXSRC_PLL_SYS << CLK_CTRL_AUXSRC_SHIFT);
    reg_wr(clk_base, CLK_GP0_CTRL, ctrl);
    reg_wr(clk_base, CLK_GP0_CTRL, ctrl | CLK_CTRL_ENABLE);
    reg_wr(clk_base, GPCLK_OE_CTRL, reg_rd(clk_base, GPCLK_OE_CTRL) | 1);

    /* GPIO4 pad: enable output with the requested drive strength; slow
     * slew unless driving at the maximum, since slower edges mean fewer
     * harmonics. Then route GPCLK0 to the pin. */
    uint32_t pad = saved.pad;
    pad &= ~(PAD_OD | PAD_IE | PAD_DRIVE_MASK | PAD_PUE | PAD_PDE | PAD_SLEWFAST);
    pad |= drive_bits << PAD_DRIVE_SHIFT;
    if (drive_ma == 12)
        pad |= PAD_SLEWFAST;
    reg_wr(pads_base, PAD_GPIO4, pad);
    printf("GPIO4 drive strength: %d mA, %s slew.\n", drive_ma,
           drive_ma == 12 ? "fast" : "slow");
    reg_wr(io_base, GPIO4_CTRL,
           (saved.gpio_ctrl & ~FUNCSEL_MASK) | FUNCSEL_GPCLK0);

    return 0;
}

static uint64_t now_ns(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void *rt_loop(void *arg)
{
    uint32_t cur_div = base_div_fp;
    uint32_t cur_int = base_div_fp >> 16;
    uint64_t next, resync_limit;
    /* The deadline is integer nanoseconds plus a fractional accumulator,
     * so precision does not degrade with system uptime. */
    double frac_acc = 0.;

    (void) arg;

    /* Wait for the first sample so start-up is not counted as underruns. */
    while (__atomic_load_n(&rt_run, __ATOMIC_RELAXED) &&
           __atomic_load_n(&ring_head, __ATOMIC_ACQUIRE) == ring_tail)
        usleep(1000);

    resync_limit = (uint64_t)(64 * period_ns);
    next = now_ns();

    while (__atomic_load_n(&rt_run, __ATOMIC_RELAXED)) {
        uint64_t now;

        do {
            now = now_ns();
        } while (now < next && __atomic_load_n(&rt_run, __ATOMIC_RELAXED));

        /* If we were preempted or throttled for a long time, resynchronize
         * instead of bursting thousands of samples. */
        if (now - next > resync_limit) {
            next = now;
            __atomic_fetch_add(&resync_count, 1, __ATOMIC_RELAXED);
        }
        frac_acc += period_ns;
        uint64_t step = (uint64_t)frac_acc;
        frac_acc -= step;
        next += step;

        uint32_t tail = ring_tail;
        if (__atomic_load_n(&ring_head, __ATOMIC_ACQUIRE) != tail) {
            cur_div = ring[tail & (RING_SIZE - 1)];
            __atomic_store_n(&ring_tail, tail + 1, __ATOMIC_RELEASE);
        } else {
            __atomic_fetch_add(&underrun_count, 1, __ATOMIC_RELAXED);
            continue;  /* keep the previous frequency */
        }

        /* DIV_INT only changes when modulating across an integer divider
         * ratio. The two registers cannot be written atomically; order the
         * writes so the transient divider seen between them errs toward a
         * larger division (lower frequency) in both directions. */
        uint32_t div_int = cur_div >> 16;
        if (div_int > cur_int) {
            clk_base[CLK_GP0_DIV_INT/4] = div_int;
            cur_int = div_int;
        }
        clk_base[CLK_GP0_DIV_FRAC/4] = cur_div << 16;
        if (div_int < cur_int) {
            clk_base[CLK_GP0_DIV_INT/4] = div_int;
            cur_int = div_int;
        }
    }
    return NULL;
}

/* A busy-waiting SCHED_FIFO thread is dequeued by the kernel's real-time
 * throttling for ~50 ms out of every second (sched_rt_runtime_us), which
 * would stall the modulation once per second. Disable the throttling while
 * transmitting; rp1_fm_stop() restores the previous setting. */
static void disable_rt_throttling(void)
{
    int fd = open("/proc/sys/kernel/sched_rt_runtime_us", O_RDWR);
    ssize_t n;

    if (fd >= 0) {
        n = read(fd, saved_rt_runtime, sizeof(saved_rt_runtime) - 1);
        if (n > 0) {
            saved_rt_runtime[n] = '\0';
            if (atoi(saved_rt_runtime) == -1) {  /* already disabled */
                close(fd);
                return;
            }
            if (pwrite(fd, "-1", 2, 0) == 2) {
                rt_runtime_saved = 1;
                close(fd);
                return;
            }
        }
        close(fd);
    }
    fprintf(stderr, "Warning: could not disable real-time throttling "
            "(sched_rt_runtime_us); expect a ~50 ms modulation stall "
            "every second.\n");
}

static void restore_rt_throttling(void)
{
    if (!rt_runtime_saved)
        return;
    rt_runtime_saved = 0;

    int fd = open("/proc/sys/kernel/sched_rt_runtime_us", O_WRONLY);
    if (fd < 0)
        return;
    if (write(fd, saved_rt_runtime, strlen(saved_rt_runtime)) < 0)
        fprintf(stderr, "Warning: could not restore sched_rt_runtime_us.\n");
    close(fd);
}

int rp1_fm_start(float ppm)
{
    struct sched_param sp;
    cpu_set_t cpus;
    pthread_attr_t attr;
    sigset_t sig_all, sig_old;
    int err;

    period_ns = 1e9 / (SAMPLE_RATE * (1. + ppm / 1e6));

    /* Avoid page faults in the real-time path. */
    if (mlockall(MCL_CURRENT | MCL_FUTURE) < 0)
        fprintf(stderr, "Warning: mlockall failed: %m.\n");

    disable_rt_throttling();

    rt_run = 1;
    pthread_attr_init(&attr);
    /* Block all signals in the real-time thread, so that fatal signals are
     * always delivered to the main thread, whose handler joins us. */
    sigfillset(&sig_all);
    pthread_sigmask(SIG_SETMASK, &sig_all, &sig_old);
    err = pthread_create(&rt_thread, &attr, rt_loop, NULL);
    pthread_sigmask(SIG_SETMASK, &sig_old, NULL);
    pthread_attr_destroy(&attr);
    if (err) {
        fprintf(stderr, "Failed to create real-time thread: %s.\n",
                strerror(err));
        return -1;
    }
    rt_started = 1;

    /* Pin to the last core and raise to SCHED_FIFO; failure of either is
     * not fatal, just more jitter. */
    CPU_ZERO(&cpus);
    CPU_SET(sysconf(_SC_NPROCESSORS_ONLN) - 1, &cpus);
    if (pthread_setaffinity_np(rt_thread, sizeof(cpus), &cpus))
        fprintf(stderr, "Warning: could not pin the real-time thread.\n");
    memset(&sp, 0, sizeof(sp));
    sp.sched_priority = 50;
    if (pthread_setschedparam(rt_thread, SCHED_FIFO, &sp))
        fprintf(stderr, "Warning: could not set SCHED_FIFO priority.\n");

    return 0;
}

int rp1_fm_free_slots(void)
{
    uint32_t tail = __atomic_load_n(&ring_tail, __ATOMIC_ACQUIRE);

    return RING_SIZE - 1 - (int)(ring_head - tail);
}

void rp1_fm_push_dval(float dval)
{
    /* Positive dval lowers the frequency, like the original code where it
     * was added to the clock divider. */
    uint32_t head = ring_head;

    ring[head & (RING_SIZE - 1)] = div_fp_for(carrier_hz - dval * dval_to_hz);
    __atomic_store_n(&ring_head, head + 1, __ATOMIC_RELEASE);
}

uint64_t rp1_fm_underruns(void)
{
    return __atomic_load_n(&underrun_count, __ATOMIC_RELAXED);
}

uint64_t rp1_fm_resyncs(void)
{
    return __atomic_load_n(&resync_count, __ATOMIC_RELAXED);
}

void rp1_fm_stop(void)
{
    if (rt_started) {
        rt_started = 0;
        __atomic_store_n(&rt_run, 0, __ATOMIC_RELAXED);
        /* If a signal was somehow delivered to the real-time thread itself,
         * this runs on it: skip the self-join. */
        if (!pthread_equal(pthread_self(), rt_thread))
            pthread_join(rt_thread, NULL);
    }

    restore_rt_throttling();

    if (saved.valid) {
        /* Disable the clock and output first, then restore everything. */
        reg_wr(clk_base, CLK_GP0_CTRL,
               reg_rd(clk_base, CLK_GP0_CTRL) & ~CLK_CTRL_ENABLE);
        reg_wr(clk_base, GPCLK_OE_CTRL, saved.oe);
        reg_wr(clk_base, CLK_GP0_DIV_INT, saved.div_int);
        reg_wr(clk_base, CLK_GP0_DIV_FRAC, saved.div_frac);
        reg_wr(clk_base, CLK_GP0_CTRL, saved.ctrl);
        reg_wr(io_base, GPIO4_CTRL, saved.gpio_ctrl);
        reg_wr(pads_base, PAD_GPIO4, saved.pad);
        saved.valid = 0;
    }
}
