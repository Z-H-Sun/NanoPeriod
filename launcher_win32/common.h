/* Included first by every C file of the launcher. */
#ifndef COMMON_H
#define COMMON_H

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600    /* Windows Vista: CancelSynchronousIo */
#endif

#include <windows.h>

#include "app.h"

#endif
