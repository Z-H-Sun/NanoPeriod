/* Strings on the process heap, and their conversion from and to bytes.  Every
 * string returned here is given back with release(). */
#ifndef TEXT_H
#define TEXT_H

#include "common.h"
#include <stdarg.h>

void release(void *block);
WCHAR *join(const WCHAR *first, ...);
WCHAR *vjoin(const WCHAR *first, va_list list);
WCHAR *error_text(DWORD code);
WCHAR *decode(const char *bytes, int size, int *length);
char *encode_utf8(const WCHAR *text, int length, int *size);

#endif
