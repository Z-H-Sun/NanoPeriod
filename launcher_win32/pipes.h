/* Pipes that Python writes into, read by threads of their own. */
#ifndef PIPES_H
#define PIPES_H

#include "common.h"

#define KEPT_BYTES 65536       /* how much of each output is kept */

/* What Python wrote into one pipe: its beginning or its end. */
typedef struct {
    BOOL beginning;            /* keep the beginning, else the end */
    HANDLE pipe;               /* read end */
    HANDLE thread;             /* the reader */
    char data[KEPT_BYTES];
    DWORD size;
    BOOL cut;                  /* some output was dropped */
} Output;

HANDLE open_pipe(Output *output);
void start_reading(Output *output);
void finish_reading(Output *first, Output *second);
void close_output(Output *output);
WCHAR *excerpt(const Output *output, int chars);

#endif
