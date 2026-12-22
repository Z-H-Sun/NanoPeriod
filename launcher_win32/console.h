/* The console and the standard handles: what Python gets as stdin, stdout and
 * stderr, and where the launcher's own messages go. */
#ifndef CONSOLE_H
#define CONSOLE_H

#include "common.h"

extern BOOL console;           /* Python has a console (--no-gui) */

void open_console(void);
HANDLE inheritable(DWORD which);
void report(UINT icon, const WCHAR *first, ...);
void close_console(void);

#endif
