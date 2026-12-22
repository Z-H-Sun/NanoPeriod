/* Starts MAIN_APP_NAME.py with the user's own Python (python.exe, else pythonw.exe).
 *
 * The launcher is a GUI program (wWinMain; gcc -mwindows, /SUBSYSTEM:WINDOWS in
 * Visual C++), so starting it never opens a console window.  It waits for
 * Python to exit and returns Python's exit code.
 *
 * Where Python's output goes (console.c, pipes.c)
 *   - Standard handles that are redirected to a file or a pipe
 *     (`NanoPeriod.exe --no-gui a.tif > out.txt 2> errors.txt`) are passed on as
 *     they are.  The launcher's own messages go to stderr as well.
 *   - With --no-gui, the others go to the console the launcher was started from.
 *     cmd does not wait for a GUI program, so its prompt comes back before the
 *     results; `start /w NanoPeriod.exe --no-gui ...` lets cmd wait for them.
 *     Started without a console (from Explorer, a shortcut), the launcher opens
 *     a console window of its own, which waits for a key before it closes.
 *   - Otherwise Python runs without a console window, and what it writes goes
 *     into two pipes.  If it exits with an error, the end of stderr (the
 *     traceback, also when Python cannot even import the program) is shown in a
 *     message box; else the beginning of stdout, if anything was printed
 *     (--help, --version).
 *
 * Bringing Python's window to the front
 *   Windows lets only some processes bring a window to the front: the process
 *   that owns the window the user is working with (the foreground window), a
 *   process started by it, the process that received the last input, and a
 *   process that one of these has allowed to (AllowSetForegroundWindow).  Any
 *   other process's new window opens behind and flashes on the taskbar.  When
 *   the user starts the launcher, Explorer owns the foreground window, so the
 *   launcher may bring a window to the front.  Python, however, is started by
 *   the launcher, which owns no window and so is not the foreground process:
 *   the launcher passes its permission on with AllowSetForegroundWindow.  The
 *   permission ends as soon as the user clicks or types somewhere else.
 */
#include "common.h"

#include <stdio.h>

#include "console.h"
#include "pipes.h"
#include "text.h"

#define BOX_CHARS 3000         /* how much of an output a message box shows */

static Output out, err;        /* zero-filled (.bss): out.beginning is set in wWinMain */


/* The folder of this exe, without a trailing backslash. */
static WCHAR *own_folder(HINSTANCE hInst) {
    DWORD size = MAX_PATH, length;
    WCHAR *path;
    for (;;) {
        path = HeapAlloc(GetProcessHeap(), 0, size * sizeof(WCHAR));
        if (!path)
            ExitProcess(1);
        length = GetModuleFileName(hInst, path, size);
        if (length && length < size)
            break;
        release(path);
        if (!length || size >= 32768)
            ExitProcess(1);
        size *= 2;
    }
    while (length && path[length - 1] != L'\\' && path[length - 1] != L'/')
        --length;
    path[length ? length - 1 : 0] = L'\0';
    return path;
}

/* The full path of an executable on the search path, or NULL. */
static WCHAR *search(const WCHAR *name) {
    DWORD size = SearchPath(NULL, name, NULL, 0, NULL, NULL);
    if (!size)
        return NULL;
    WCHAR *path = HeapAlloc(GetProcessHeap(), 0, size * sizeof(WCHAR));
    if (path && !SearchPath(NULL, name, NULL, size, path, NULL)) {
        release(path);
        path = NULL;
    }
    return path;
}


/* lpCmdLine: the command line after the program's own name, as the C runtime
 * finds it; nCmdShow: the window state the launcher was started with. */
int WINAPI wWinMain(_In_ HINSTANCE hInstance, _In_opt_ HINSTANCE hPrevInstance,
                    _In_ LPWSTR lpCmdLine, _In_ int nCmdShow) {
    DWORD code = 1;    /* the launcher's own failures */
    WCHAR *folder = NULL, *script = NULL, *python = NULL, *command = NULL;
    WCHAR *printed = NULL, *problems = NULL;    /* what went into the pipes */
    STARTUPINFO si = {0};
    PROCESS_INFORMATION pi = {0};
    DWORD failure;
    BOOL started_python;

    UNREFERENCED_PARAMETER(hPrevInstance);
    out.beginning = TRUE;    // stdout: --help and the like; stderr: the traceback at its end
    open_console();

    folder = own_folder(hInstance);
    script = join(folder, WT(MAIN_APP_PATH) L"\\" WT(MAIN_APP_NAME) L".py", NULL);
    if (GetFileAttributes(script) == INVALID_FILE_ATTRIBUTES) {
        report(MB_ICONERROR, L"Cannot find ", script, NULL);
        goto done;
    }
    // python.exe first (every distribution has it), pythonw.exe else; both work
    // alike here, as the launcher gives Python its standard handles itself
    python = search(L"python.exe");
    if (!python)
        python = search(L"pythonw.exe");
    if (!python) {
        report(MB_ICONERROR, L"Python was not found. Install Python 3.6 or later and make "
               L"sure that python.exe is on the PATH.", NULL);
        goto done;
    }
    command = join(L"\"", python, L"\" \"", script, L"\" ", lpCmdLine, NULL);

    // Standard handles: as open_console() found them, else pipes.  They reach
    // Python through STARTF_USESTDHANDLES; they must be inheritable and
    // CreateProcess must be told to inherit handles.  Python opens sys.stdout and
    // sys.stderr on them, so it needs no code of its own for this.
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    // the window state of a shortcut ("Run: Minimized") applies to Python's first
    // window (SW_SHOWDEFAULT: the launcher was given none)
    if (nCmdShow != SW_SHOWDEFAULT) {
        si.dwFlags |= STARTF_USESHOWWINDOW;
        si.wShowWindow = (WORD)nCmdShow;
    }
    si.hStdInput = inheritable(STD_INPUT_HANDLE);
    si.hStdOutput = inheritable(STD_OUTPUT_HANDLE);
    si.hStdError = inheritable(STD_ERROR_HANDLE);
    if (!console) {
        if (!si.hStdOutput)
            si.hStdOutput = open_pipe(&out);
        if (!si.hStdError)
            si.hStdError = open_pipe(&err);
        // Python writes to a pipe in the ANSI code page, which cannot hold every
        // file name in a traceback; UTF-8 can (Python inherits the environment)
        if (!GetEnvironmentVariable(L"PYTHONIOENCODING", NULL, 0))
            SetEnvironmentVariable(L"PYTHONIOENCODING", L"utf-8");
    }

    // CREATE_NO_WINDOW: python.exe gets a console that never has a window, so no
    // window flashes, whichever terminal is the default.  With --no-gui, python.exe
    // shares the launcher's console.
    started_python = CreateProcess(python, command, NULL, NULL, TRUE,
                                   console ? 0 : CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    failure = GetLastError();
    // Python has its own copies now; the pipes end when Python's copies are closed
    if (si.hStdInput)
        CloseHandle(si.hStdInput);
    if (si.hStdOutput)
        CloseHandle(si.hStdOutput);
    if (si.hStdError)
        CloseHandle(si.hStdError);
    if (!started_python) {
        WCHAR *why = error_text(failure);
        report(MB_ICONERROR, L"Cannot start ", command, L"\n\n", why, NULL);
        release(why);
        goto done;
    }
    // Pass on the permission to bring a window to the front (see the top of this
    // file).  It reaches Python only, not processes that Python starts: a venv's
    // python.exe, which starts the base Python, would need ASFW_ANY instead.
    AllowSetForegroundWindow(pi.dwProcessId);

    start_reading(&out);
    start_reading(&err);
    WaitForSingleObject(pi.hProcess, INFINITE);
    code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    finish_reading(&out, &err);

    // Without a console, tell what happened (with a console, Python has said it
    // there).  The pipes hold nothing of an output that went elsewhere.
    if (!console) {
        printed = excerpt(&out, BOX_CHARS);
        problems = excerpt(&err, BOX_CHARS);
        if (code) {
            WCHAR heading[96];
            swprintf(heading, 96, code > 0xFFFF ? L"%ls stopped with error 0x%08lX."
                                                : L"%ls stopped with error %lu.",
                     WT(MAIN_APP_NAME), code);
            heading[95] = L'\0';
            const WCHAR *why = *problems ? problems : printed;    // a traceback is on stderr
            report(MB_ICONERROR, heading, *why ? L"\n\n" : L"", why, NULL);
        } else if (*printed) {    // --help, --version, or --no-gui without a console
            report(MB_ICONINFORMATION, printed, *problems ? L"\n\n" : L"", problems, NULL);
        }
    }

done:
    release(printed);
    release(problems);
    close_output(&out);
    close_output(&err);
    release(command);
    release(python);
    release(script);
    release(folder);
    close_console();
    return (int)code;
}
