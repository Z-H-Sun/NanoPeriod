/* Settings shared by app.c and app.rc. */
#ifndef APP_H
#define APP_H

#ifndef MAIN_APP_NAME
#define MAIN_APP_NAME "NanoPeriod"    /* the script is MAIN_APP_NAME ".py" */
#endif
#ifndef MAIN_APP_PATH
#define MAIN_APP_PATH ""              /* its folder relative to the exe, e.g. "\\src" */
#endif

#define WT(text) WT_(text)     /* a narrow string macro as a wide string */
#define WT_(text) L##text
#define STRINGIFY(x) STRINGIFY_(x)    /* convert number to text */
#define STRINGIFY_(x) #x

/* The version, MAJOR.MINOR.PATCH: build.bat passes the numbers of __version__
 * in the Python program; 1.0.0 if they are missing. */
#if !defined(APP_MAJOR) || !defined(APP_MINOR) || !defined(APP_PATCH)
#undef APP_MAJOR
#undef APP_MINOR
#undef APP_PATCH
#define APP_MAJOR 1
#define APP_MINOR 0
#define APP_PATCH 0
#endif
#define APP_VERSION STRINGIFY(APP_MAJOR) "." STRINGIFY(APP_MINOR) "." STRINGIFY(APP_PATCH) ".0"

#endif
