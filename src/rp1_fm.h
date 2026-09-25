/*
 * PiFmRds - FM/RDS transmitter for the Raspberry Pi
 *
 * RP1 backend for the Raspberry Pi 5: generates the FM carrier with the
 * RP1's clk_gp0 clock generator on GPIO4, and modulates it by rewriting
 * the fractional clock divider at 228 kHz from a real-time thread.
 *
 * See rp1_fm.c for details.
 */

#ifndef RP1_FM_H
#define RP1_FM_H

#include <stdint.h>

/* Map RP1 registers and start an unmodulated carrier on GPIO4.
 * drive_ma is the GPIO4 pad drive strength: 2, 4, 8 or 12 (mA). Lower
 * settings mean a weaker signal and, with the slower edges that come with
 * them, fewer harmonics; 12 also enables fast slew. */
int rp1_fm_setup(uint32_t carrier_freq, int drive_ma);

/* Start the real-time thread that applies one frequency sample every
 * 1/228000 s (adjusted by ppm). Call after rp1_fm_setup(). */
int rp1_fm_start(float ppm);

/* Number of samples that can currently be pushed without blocking. */
int rp1_fm_free_slots(void);

/* Push one frequency sample. dval uses the same unit as the original
 * BCM283x code path: one 12-bit fractional-divider LSB at PLLFREQ=500MHz,
 * i.e. carrier^2 / (4096 * 500e6) Hz of deviation per unit.
 * The caller must never push more samples than the latest call to
 * rp1_fm_free_slots() returned; there is no full-ring check here. */
void rp1_fm_push_dval(float dval);

/* Cumulative count of times the real-time thread ran out of samples. */
uint64_t rp1_fm_underruns(void);

/* Cumulative count of times the real-time thread was stopped from running
 * for so long (>64 sample periods) that it had to drop the backlog. */
uint64_t rp1_fm_resyncs(void);

/* Stop the thread, kill the carrier and restore all touched registers.
 * Safe to call at any time, including before setup. */
void rp1_fm_stop(void);

#endif /* RP1_FM_H */
