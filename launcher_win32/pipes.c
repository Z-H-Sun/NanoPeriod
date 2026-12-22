/* Pipes that Python writes into, read by threads of their own. */
#include "pipes.h"

#include "text.h"

#define DRAIN_MS 1000          /* time for the pipes to empty after Python exits */

/* Keeps the beginning or the end of what arrives through a pipe (thread procedure). */
static DWORD WINAPI collect(LPVOID parameter) {
    Output *output = parameter;
    char chunk[4096];
    DWORD got;
    while (ReadFile(output->pipe, chunk, sizeof(chunk), &got, NULL) && got) {
        if (output->beginning) {
            DWORD room = KEPT_BYTES - output->size;
            if (got > room) {
                got = room;
                output->cut = TRUE;
            }
        } else if (output->size + got > KEPT_BYTES) {
            DWORD drop = output->size + got - KEPT_BYTES;
            memmove(output->data, output->data + drop, (size_t)output->size - drop);
            output->size -= drop;
            output->cut = TRUE;
        }
        memcpy(output->data + output->size, chunk, got);
        output->size += got;
    }
    return 0;
}

/* A pipe for Python to write into; returns its inheritable write end, or NULL. */
HANDLE open_pipe(Output *output) {
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), NULL, TRUE};
    HANDLE write_end = NULL;
    if (!CreatePipe(&output->pipe, &write_end, &inherit, 0))
        return NULL;
    SetHandleInformation(output->pipe, HANDLE_FLAG_INHERIT, 0);
    return write_end;
}

/* Starts reading the pipe, if it was opened. */
void start_reading(Output *output) {
    if (output->pipe)
        output->thread = CreateThread(NULL, 0, collect, output, 0, NULL);
}

/* Waits for the readers to reach the end of their pipes.  A pipe ends when every
 * copy of its write end is closed.  A process that Python started may have
 * inherited one and still be running, so the readers get DRAIN_MS to finish and
 * are then stopped. */
void finish_reading(Output *first, Output *second) {
    HANDLE threads[2];
    DWORD count = 0, i;
    if (first->thread)
        threads[count++] = first->thread;
    if (second->thread)
        threads[count++] = second->thread;
    if (count && WaitForMultipleObjects(count, threads, TRUE, DRAIN_MS) == WAIT_TIMEOUT) {
        for (i = 0; i < count; ++i)
            CancelSynchronousIo(threads[i]);
        WaitForMultipleObjects(count, threads, TRUE, INFINITE);
    }
}

/* Closes the reader and the pipe. */
void close_output(Output *output) {
    if (output->thread)
        CloseHandle(output->thread);
    if (output->pipe)
        CloseHandle(output->pipe);
    output->thread = output->pipe = NULL;
}

/* An output as text (UTF-8, as asked for with PYTHONIOENCODING, else the ANSI
 * code page); at most `chars` characters, trailing line breaks removed. */
WCHAR *excerpt(const Output *output, int chars) {
    const char *data = output->data;
    int size = (int)output->size;
    BOOL cut = output->cut;
    if (cut && output->beginning) {                     /* a character cut in half */
        while (size && (data[size - 1] & 0xC0) == 0x80)
            --size;
        if (size && (data[size - 1] & 0xC0) == 0xC0)
            --size;
    } else if (cut) {
        while (size && (*data & 0xC0) == 0x80) {
            ++data;
            --size;
        }
    }
    while (size && (data[size - 1] == '\r' || data[size - 1] == '\n'))
        --size;
    int length;
    WCHAR *text = decode(data, size, &length);
    const WCHAR *shown = text;
    if (length > chars) {
        if (output->beginning)
            text[chars] = L'\0';
        else
            shown += length - chars;
        cut = TRUE;
    }
    if (!cut)
        return text;
    WCHAR *marked = output->beginning ? join(shown, L"\n...", NULL) : join(L"...", shown, NULL);
    release(text);
    return marked;
}
