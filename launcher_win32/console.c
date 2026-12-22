/* The console and the standard handles: what Python gets as stdin, stdout and
 * stderr, and where the launcher's own messages go. */
#include "console.h"

#include <shellapi.h>
#include <wchar.h>

#include "text.h"

BOOL console;
static BOOL own;               /* the console is the launcher's own, not its parent's */

/* stdin, stdout and stderr as Python gets them (NULL: none, for the caller to
 * fill), indexed by WHICH */
static HANDLE standard[3];
static const DWORD WHICH[3] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};

/* Whether --no-gui is among the arguments (argparse also takes "--no-gu"). */
static BOOL no_gui(void) {
    int count, i;
    BOOL found = FALSE;
    WCHAR **argv = CommandLineToArgvW(GetCommandLine(), &count);
    if (!argv)
        return FALSE;
    for (i = 1; i < count && !found; ++i) {
        size_t length = wcslen(argv[i]);
        if (wcscmp(argv[i], L"--") == 0)
            break;
        found = length >= 7 && length <= 8 && wcsncmp(argv[i], L"--no-gui", length) == 0;
    }
    LocalFree(argv);
    return found;
}

/* The launcher outlives a Ctrl+C or Ctrl+Break on the console; Python gets it as usual. */
static BOOL WINAPI on_control(DWORD type) {
    return type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT;
}

/* A standard handle of this process if it leads to a file or a pipe (or, with
 * `console_too`, to a console); else NULL. */
static HANDLE usable(DWORD which, BOOL console_too) {
    HANDLE handle = GetStdHandle(which);
    if (!handle || handle == INVALID_HANDLE_VALUE)
        return NULL;
    DWORD type = GetFileType(handle);
    if (type == FILE_TYPE_DISK || type == FILE_TYPE_PIPE || (console_too && type == FILE_TYPE_CHAR))
        return handle;
    return NULL;
}

/* Decides once where stdin, stdout and stderr go: redirected to a file or a pipe
 * (`> out.txt`), else, with --no-gui, to the console of the program that started
 * the launcher, or to a console window of the launcher's own if that program has
 * none (started from Explorer); else nowhere yet (the caller gives Python pipes). */
void open_console(void) {
    int i;
    // The redirected handles first: attaching to a console (or opening one)
    // points all three standard handles at the console, also those redirected
    // to a file.
    for (i = 0; i < 3; ++i)
        standard[i] = usable(WHICH[i], FALSE);
    if (!no_gui())
        return;
    // A GUI program has no console of its own; attaching gives it the console of
    // cmd (or PowerShell, ...) without opening a window.  (A GUI program started
    // from cmd may hold cmd's console handles before attaching; they are of no
    // use to Python then.)  A console window of its own is only worth opening for
    // the results: with stdout redirected, stderr goes into a pipe as without
    // --no-gui, and an error ends up in a message box.
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        console = TRUE;
    } else if (!standard[1] && AllocConsole()) {
        console = own = TRUE;
        SetConsoleTitle(WT(MAIN_APP_NAME));
    }
    if (console) {
        SetConsoleCtrlHandler(on_control, TRUE);
        for (i = 0; i < 3; ++i)
            if (!standard[i])
                standard[i] = usable(WHICH[i], TRUE);
    }
}

/* An inheritable copy of the handle that Python gets for stdin, stdout or stderr
 * (STD_..._HANDLE), or NULL.  A copy rather than the handle itself:
 *   - only handles marked inheritable reach Python, and a handle that the
 *     launcher got from AttachConsole or AllocConsole need not be;
 *   - the caller closes the copies once Python has its own, as it closes the
 *     pipes' write ends, while the launcher keeps using stderr for report();
 *   - on Windows 7 and before, console handles are not kernel handles, so
 *     SetHandleInformation cannot mark them inheritable, but DuplicateHandle
 *     copies them. */
HANDLE inheritable(DWORD which) {
    HANDLE self = GetCurrentProcess(), copy = NULL;
    int i;
    for (i = 0; i < 3; ++i)
        if (WHICH[i] == which && standard[i])
            DuplicateHandle(self, standard[i], self, &copy, 0, TRUE, DUPLICATE_SAME_ACCESS);
    return copy;
}

/* Writes a line to a console, or to a file or a pipe in UTF-8. */
static BOOL write_line(HANDLE handle, const WCHAR *text) {
    WCHAR *line = join(text, L"\r\n", NULL);
    DWORD length = (DWORD)wcslen(line), written = 0;
    BOOL done;
    if (GetFileType(handle) == FILE_TYPE_CHAR) {
        done = WriteConsole(handle, line, length, &written, NULL);
    } else {
        int size;
        char *bytes = encode_utf8(line, (int)length, &size);
        done = WriteFile(handle, bytes, (DWORD)size, &written, NULL);
        release(bytes);
    }
    release(line);
    return done;
}

/* A message for the user, joined from the strings given (the list ends with
 * NULL): to stderr if there is one (the console, a file or a pipe), else, or if
 * writing fails, in a box. */
void report(UINT icon, const WCHAR *first, ...) {
    va_list list;
    va_start(list, first);
    WCHAR *text = vjoin(first, list);
    va_end(list);
    if (!standard[2] || !write_line(standard[2], text))
        MessageBox(NULL, text, WT(MAIN_APP_NAME), icon | MB_OK | MB_SETFOREGROUND);
    release(text);
}

/* Waits for a key on the launcher's own console (not Shift, Ctrl, Alt and the
 * like alone), as cmd's pause does.  stdout is that console (it is only opened
 * for stdout).  A redirected stdin (`< file`, NUL) skips the pause: the Python
 * program reads nothing from stdin, so redirecting it can only mean that no one
 * is there to press a key.  (ReadConsoleInput would fail at once on it anyway,
 * without waiting.) */
static void wait_for_key(void) {
    static const WCHAR prompt[] = L"\r\n" WT(MAIN_APP_NAME) L" has finished. Press any key to exit...";
    HANDLE input = standard[0];
    INPUT_RECORD record;
    DWORD got, written, mode;
    if (!GetConsoleMode(input, &mode))    // not the console's input
        return;
    WriteConsole(standard[1], prompt, (DWORD)(sizeof(prompt) / sizeof(WCHAR) - 1), &written, NULL);
    FlushConsoleInputBuffer(input);    // keys pressed while Python ran do not count
    while (ReadConsoleInput(input, &record, 1, &got) && got) {
        WORD key = record.Event.KeyEvent.wVirtualKeyCode;
        if (record.EventType == KEY_EVENT && record.Event.KeyEvent.bKeyDown &&
            key != VK_SHIFT && key != VK_CONTROL && key != VK_MENU && key != VK_LWIN &&
            key != VK_RWIN && key != VK_CAPITAL && key != VK_NUMLOCK && key != VK_SCROLL)
            break;
    }
}

/* Leaves the console, if any.  A console window of the launcher's own would
 * close with it, so it first waits for a key: the user should be able to read
 * what Python wrote. */
void close_console(void) {
    if (own)
        wait_for_key();
    if (console)
        FreeConsole();
}
