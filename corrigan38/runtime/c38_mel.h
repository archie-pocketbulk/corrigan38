/* c38_mel.h: 40 log-mel features for each 10 ms frame of 16 kHz audio, as speech.log_mel
 * (docs/MODEL.md). C99, no malloc, no file I/O. */
#ifndef C38_MEL_H
#define C38_MEL_H
#include <math.h>
#include <stdint.h>

#define C38_RATE 16000
#define C38_WINDOW 400
#define C38_HOP 160
#define C38_FFT 512
#define C38_MELS 40
#define C38_BINS (C38_FFT / 2 + 1)
#define C38_SILENCE 1e-6f

typedef struct {
    float window[C38_WINDOW];
    float cos[C38_FFT / 2], sin[C38_FFT / 2];
    float weights[2 * C38_BINS];
    int16_t first[C38_MELS], offset[C38_MELS + 1];
    float re[C38_FFT], im[C38_FFT];
} c38_mel;

static inline double c38__mel_of(double hz)
{
    return 2595 * log10(1 + hz / 700);
}

/* Each filter is a triangle, so only its nonzero weights are kept, filter after filter. */
static inline void c38__mel_filters(c38_mel *mel)
{
    const double low = c38__mel_of(20), high = c38__mel_of(7600);
    double edges[C38_MELS + 2];
    for (int i = 0; i < C38_MELS + 2; i++)
        edges[i] = 700 * (pow(10, (low + (high - low) * i / (C38_MELS + 1)) / 2595) - 1);
    int used = 0;
    for (int m = 0; m < C38_MELS; m++) {
        mel->offset[m] = (int16_t)used;
        mel->first[m] = -1;
        for (int k = 0; k < C38_BINS; k++) {
            const double hz = (double)k * C38_RATE / C38_FFT;
            const double rising = (hz - edges[m]) / (edges[m + 1] - edges[m]);
            const double falling = (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1]);
            const double weight = rising < falling ? rising : falling;
            if (weight <= 0)
                continue;
            if (mel->first[m] < 0)
                mel->first[m] = (int16_t)k;
            mel->weights[used++] = (float)weight;
        }
    }
    mel->offset[C38_MELS] = (int16_t)used;
}

static inline void c38_mel_init(c38_mel *mel)
{
    const double pi = 3.14159265358979323846;
    for (int n = 0; n < C38_WINDOW; n++)
        mel->window[n] = (float)(0.5 - 0.5 * cos(2 * pi * n / (C38_WINDOW - 1)));
    for (int k = 0; k < C38_FFT / 2; k++) {
        mel->cos[k] = (float)cos(2 * pi * k / C38_FFT);
        mel->sin[k] = (float)-sin(2 * pi * k / C38_FFT);
    }
    c38__mel_filters(mel);
}

static inline void c38__swap(float *values, int i, int j)
{
    const float kept = values[i];
    values[i] = values[j];
    values[j] = kept;
}

static inline void c38__fft(c38_mel *mel)
{
    float *re = mel->re, *im = mel->im;
    for (int i = 1, j = 0; i < C38_FFT; i++) {
        int bit = C38_FFT >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j |= bit;
        if (i < j) {
            c38__swap(re, i, j);
            c38__swap(im, i, j);
        }
    }
    for (int size = 2; size <= C38_FFT; size <<= 1)
        for (int start = 0; start < C38_FFT; start += size)
            for (int k = 0; k < size / 2; k++) {
                const float wr = mel->cos[k * (C38_FFT / size)];
                const float wi = mel->sin[k * (C38_FFT / size)];
                const int a = start + k, b = a + size / 2;
                const float tr = re[b] * wr - im[b] * wi;
                const float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
}

/* The features of frame `frame`, which starts at sample 160 * frame and is 400 samples long. */
static inline void c38_log_mel(c38_mel *mel, const int16_t *samples, int frame, float *out)
{
    const int16_t *start = samples + C38_HOP * frame;
    for (int n = 0; n < C38_FFT; n++) {
        mel->re[n] = n < C38_WINDOW ? start[n] / 32768.0f * mel->window[n] : 0;
        mel->im[n] = 0;
    }
    c38__fft(mel);
    for (int k = 0; k < C38_BINS; k++)
        mel->re[k] = mel->re[k] * mel->re[k] + mel->im[k] * mel->im[k];
    for (int m = 0; m < C38_MELS; m++) {
        float power = 0;
        for (int i = mel->offset[m]; i < mel->offset[m + 1]; i++)
            power += mel->weights[i] * mel->re[mel->first[m] + i - mel->offset[m]];
        out[m] = logf(power + C38_SILENCE);
    }
}
#endif
