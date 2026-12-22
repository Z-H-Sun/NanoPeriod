# Windows launcher

`NanoPeriod.exe` starts `src\NanoPeriod.py` with the Python installed on the
computer. It bundles no Python and links to no Python DLL, so it works with
any Python version, including those installed later. It carries the program's
icon and version, so that NanoPeriod can be started like any Windows program:
by a double click, from a shortcut, or with an image dropped on it.

## What it does

- It passes its arguments on to the Python program unchanged.
- It looks for `python.exe`, else `pythonw.exe`, the way Windows looks for a
  program: in the launcher's folder, the current folder, the system folders
  and then on the `PATH`.
- It waits for Python and returns Python's exit code.
- It lets Python's window come to the front, as a program the user started.

## Where the output goes

The launcher decides this once, when it starts, for each of stdin, stdout and
stderr:

1. A handle redirected to a file or a pipe (`> out.txt`, `2> errors.txt`,
   `< in.txt`) is passed on to Python as it is, with or without `--no-gui`.
2. Otherwise, with `--no-gui`, Python gets a console (see below).
3. Otherwise Python gets pipes: it runs without a console window, and the
   launcher reads what it writes.

What that means in the usual cases:

| Started | Without `--no-gui` | With `--no-gui` |
|---|---|---|
| From Explorer or a shortcut | no console window; messages in a box (see below) | a console window of the launcher's own (see below) |
| From cmd or PowerShell | no console window; messages in a box | the results in that console; `start /w` lets cmd wait for them |
| With stdout redirected (`> out.txt`) | stdout in the file; errors in a box | stdout in the file; in cmd or PowerShell, errors in its console, else in a box |

**Message boxes.** Without a console, the end of what Python wrote to stderr
is shown in a message box if Python exits with an error. That is usually the
traceback, also when Python cannot even import the program. If the program
printed something to stdout (`--help`, `--version`) and exited normally, a
message box shows its beginning. A program window that opens and closes
normally shows no box.

**cmd and `--no-gui`.** The launcher is a program without a console of its own,
so cmd does not wait for it: the prompt comes back before the results, which
then appear below it. `start /w` makes cmd wait:

```
start /w NanoPeriod.exe --no-gui *.tif
```

**The launcher's own console.** With `--no-gui` and no console to use (started
from Explorer, a shortcut or the Run dialog), the launcher opens a console
window titled NanoPeriod for the results. When Python is done, it says
"NanoPeriod has finished. Press any key to exit..." and waits for a key (Shift,
Ctrl, Alt and the like alone do not count), so that the results can be read.

- With stdout redirected, the results go to the file and no window opens;
  stderr is then handled as without `--no-gui`, and an error ends up in a
  message box.
- With stdin redirected (`< file`, or NUL), the window closes as soon as Python
  is done, without waiting: the program reads nothing from stdin, so a
  redirected stdin means that no one is there to press a key.

**The launcher's own messages** (the script or Python not found, Python could
not be started) go to stderr like Python's: to the console, the file or the
pipe; with none of these, into a message box.

## Building

The result is `..\NanoPeriod.exe`, next to `src\`, which the launcher looks
for.

**With gcc** (MinGW-w64, e.g. from MSYS2), with `gcc` and `windres` on the
`PATH`:

```
build.bat
```

**With Visual Studio** (the "Desktop development with C++" workload): build the
project `launcher_win32` in `NanoPeriod.sln`, or from a Developer Command
Prompt:

```
msbuild NanoPeriod.sln /t:launcher_win32 /p:Configuration=Release /p:Platform=x64
```

- Every configuration (Debug and Release, x86 and x64) writes the same
  `NanoPeriod.exe`. After `build.bat`, use Rebuild: the exe that gcc wrote is
  newer than the sources, so a plain Build would take it as up to date.
- The C runtime is linked in, so the exe needs no Visual C++ Redistributable.
- Arguments for a debugging session go in the project's properties, under
  Debugging, Command Arguments.

The launcher uses nothing newer than Windows Vista (`_WIN32_WINNT`, and the
Windows versions declared in `app.manifest`); programs built with Visual Studio
2022 need Windows 7 or later.

## Version

The version of the exe is the `__version__` of `src\NanoPeriod.py`
(`MAJOR.MINOR.PATCH`). Both `build.bat` and the Visual Studio project read it
from there; if it cannot be read, the exe gets version 1.0.0.

## Files

| File | Purpose |
|---|---|
| `app.c` | finding the script and Python, starting Python, `wWinMain` |
| `console.c`, `console.h` | `--no-gui`, the console, the standard handles Python gets, the launcher's messages |
| `pipes.c`, `pipes.h` | the pipes that catch Python's output without a console |
| `text.c`, `text.h` | strings on the heap: joining them, error texts |
| `common.h` | included first by every C file: `UNICODE`, the Windows version, `windows.h` |
| `app.h` | settings shared by the C files and `app.rc`: the program's name and folder, the version |
| `app.rc` | resources: version information, icon, manifest |
| `app.manifest` | Common Controls 6 (current look of the message box), per-monitor DPI awareness, supported Windows versions |
| `app.ico` | the program icon |
| `build.bat` | the gcc build |
| `launcher_win32.vcxproj` | the Visual Studio build |
