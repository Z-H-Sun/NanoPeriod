/* Strings on the process heap, and their conversion from and to bytes. */
#include "text.h"

#include <wchar.h>

/* Gives back a block of the process heap (NULL: nothing). */
void release(void *block) {
    if (block)
        HeapFree(GetProcessHeap(), 0, block);
}

/* The concatenation of the strings in a list that ends with NULL. */
WCHAR *vjoin(const WCHAR *first, va_list list) {
    va_list again;
    size_t size = 1;
    const WCHAR *part;
    va_copy(again, list);
    for (part = first; part; part = va_arg(again, const WCHAR *))
        size += wcslen(part);
    va_end(again);
    WCHAR *text = HeapAlloc(GetProcessHeap(), 0, size * sizeof(WCHAR)), *end = text;
    if (!text)
        ExitProcess(1);
    // each part is copied once (wcscat would search the result for its end every time)
    for (part = first; part; part = va_arg(list, const WCHAR *)) {
        size_t length = wcslen(part);
        memcpy(end, part, length * sizeof(WCHAR));
        end += length;
    }
    *end = L'\0';
    return text;
}

/* The concatenation of the strings given (the list ends with NULL). */
WCHAR *join(const WCHAR *first, ...) {
    va_list list;
    va_start(list, first);
    WCHAR *text = vjoin(first, list);
    va_end(list);
    return text;
}

/* Bytes as text: UTF-8, else (not valid UTF-8) the ANSI code page.  The result
 * ends with a zero; its length, without it, goes to `length` if not NULL. */
WCHAR *decode(const char *bytes, int size, int *length) {
    UINT page = CP_UTF8;
    int count = MultiByteToWideChar(page, MB_ERR_INVALID_CHARS, bytes, size, NULL, 0);
    if (!count) {
        page = CP_ACP;
        count = MultiByteToWideChar(page, 0, bytes, size, NULL, 0);
    }
    WCHAR *text = HeapAlloc(GetProcessHeap(), 0, ((size_t)count + 1) * sizeof(WCHAR));
    if (!text)
        ExitProcess(1);
    MultiByteToWideChar(page, 0, bytes, size, text, count);
    text[count] = L'\0';
    if (length)
        *length = count;
    return text;
}

/* The first `length` characters of a text in UTF-8; their number of bytes goes
 * to `size` (no zero is added). */
char *encode_utf8(const WCHAR *text, int length, int *size) {
    int count = WideCharToMultiByte(CP_UTF8, 0, text, length, NULL, 0, NULL, NULL);
    char *bytes = HeapAlloc(GetProcessHeap(), 0, count ? (size_t)count : 1);
    if (!bytes)
        ExitProcess(1);
    WideCharToMultiByte(CP_UTF8, 0, text, length, bytes, count, NULL, NULL);
    *size = count;
    return bytes;
}

/* The text of a Windows error code. */
WCHAR *error_text(DWORD code) {
    WCHAR *system = NULL;    /* LocalAlloc'ed by FormatMessage */
    FormatMessage(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                  FORMAT_MESSAGE_IGNORE_INSERTS, NULL, code, 0, (WCHAR *)&system, 0, NULL);
    WCHAR *text = join(system ? system : L"", NULL);
    LocalFree(system);
    return text;
}
