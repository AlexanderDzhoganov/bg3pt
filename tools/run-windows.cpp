// Process-scoped launcher for the Windows Vulkan build.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <commdlg.h>

#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using std::wstring;

constexpr auto usage = L"Open run-windows.exe and select Baldurs Gate 3\\bin\\bg3.exe.\n"
                       L"Or run run-windows.exe [--check] \"path\\to\\bin\\bg3.exe\" [game arguments]\n";

void print(const wstring& text, bool error = false) {
    HANDLE out = GetStdHandle(error ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
    DWORD mode, written;
    if (GetConsoleMode(out, &mode)) {
        WriteConsoleW(out, text.data(), DWORD(text.size()), &written, nullptr);
        return;
    }
    const int size =
        WideCharToMultiByte(CP_UTF8, 0, text.data(), int(text.size()), nullptr, 0, nullptr, nullptr);
    std::string utf8(size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), int(text.size()), utf8.data(), size, nullptr, nullptr);
    WriteFile(out, utf8.data(), DWORD(utf8.size()), &written, nullptr);
}

wstring setting(const wchar_t* name) {
    DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (!n)
        return {};
    wstring value(n, L'\0');
    n = GetEnvironmentVariableW(name, value.data(), n);
    if (!n || n >= value.size())
        throw wstring(L"Could not read ") + name;
    value.resize(n);
    return value;
}

void set(const wchar_t* name, const wstring& value) {
    if (!SetEnvironmentVariableW(name, value.c_str()))
        throw wstring(L"Could not set ") + name;
}

void prepend(const wchar_t* name, const wstring& entry) {
    auto before = setting(name);
    set(name, before.empty() ? entry : entry + L";" + before);
}

fs::path layerFolder() {
    auto dir = setting(L"BG3PT_BIN");
    if (!dir.empty())
        return fs::absolute(dir);
    wstring full(32768, L'\0');
    auto count = GetModuleFileNameW(nullptr, full.data(), DWORD(full.size()));
    if (!count || count >= full.size())
        throw wstring(L"Could not find the launcher folder.");
    full.resize(count);
    return fs::path(full).parent_path();
}

void checkLayer(const fs::path& dir) {
    if (dir.native().find(L';') != wstring::npos)
        throw wstring(L"Move BG3PT to a folder without a semicolon in its path.");
    constexpr const wchar_t* files[] = {
        L"bg3pt.dll",
        L"bg3pt.json",
#include "release_shaders.inc"
    };
    for (auto file : files) {
        auto path = dir / file;
        if (!fs::is_regular_file(path) || fs::file_size(path) == 0)
            throw wstring(L"Missing or empty file ") + path.native();
    }
}

fs::path selectGame() {
    wchar_t file[32768] = L"bg3.exe";
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.lpstrTitle = L"Open Baldur's Gate 3 with BG3PT";
    dialog.lpstrFilter = L"Baldur's Gate 3 (Vulkan)\0bg3.exe\0";
    dialog.lpstrFile = file;
    dialog.nMaxFile = DWORD(std::size(file));
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_DONTADDTORECENT;
    if (!GetOpenFileNameW(&dialog)) {
        if (CommDlgExtendedError())
            throw wstring(L"Could not open the file picker.\n") + usage;
        return {};
    }
    return file;
}

void checkElevation() {
    HANDLE token{};
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
        throw wstring(L"Could not check the launcher's permissions.");
    TOKEN_ELEVATION elevation{};
    DWORD size;
    auto ok = GetTokenInformation(token, TokenElevation, &elevation, sizeof(elevation), &size);
    CloseHandle(token);
    if (!ok || elevation.TokenIsElevated)
        throw wstring(L"Start BG3PT as a regular user. Vulkan ignores user layer paths when elevated.");
}

// CreateProcessW takes one command line. In a quoted argument, runs of
// backslashes must be doubled before a quote or the end of the argument.
wstring quote(std::wstring_view arg) {
    wstring result = L"\"";
    size_t slashes = 0;
    for (auto c : arg) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        result.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        result += c;
    }
    result.append(2 * slashes, L'\\');
    return result + L"\"";
}

int launch(const fs::path& exe, const fs::path& dir, int argc, wchar_t** argv) {
    checkElevation();
    auto data = setting(L"BG3PT_DATA");
    if (data.empty()) {
        auto local = setting(L"LOCALAPPDATA");
        if (local.empty())
            throw wstring(L"Set BG3PT_DATA to a writable folder.");
        data = (fs::path(local) / L"BG3PT").native();
    }
    auto state = fs::absolute(data);
    fs::create_directories(state);
    // These variables belong only to the launcher and its game process.
    set(L"BG3PT_BIN", dir.native());
    set(L"BG3PT_DATA", state.native());
    for (auto name : {L"BG3PT_RT", L"BG3PT_RR", L"BG3PT_CULL"})
        if (setting(name).empty())
            set(name, L"1");
    prepend(setting(L"VK_LAYER_PATH").empty() ? L"VK_ADD_LAYER_PATH" : L"VK_LAYER_PATH", dir.native());
    prepend(L"VK_INSTANCE_LAYERS", L"VK_LAYER_BG3PT_lighting");

    wstring args = quote(exe.native());
    for (int i = 2; i < argc; ++i)
        args += L" " + quote(argv[i]);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), args.data(), nullptr, nullptr, FALSE, 0, nullptr,
                        exe.parent_path().c_str(), &startup, &process)) {
        auto code = GetLastError();
        throw wstring(L"Could not start bg3.exe. Windows error ") + std::to_wstring(code);
    }
    CloseHandle(process.hThread);
    print(L"BG3PT log at " + (state / L"bg3pt.log").native() + L"\n");
    DWORD result = 1;
    if (WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0)
        GetExitCodeProcess(process.hProcess, &result);
    CloseHandle(process.hProcess);
    return int(result);
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    const bool interactive = argc == 1;
    const bool check = argc > 1 && std::wstring_view(argv[1]) == L"--check";
    if (argc > 1 && std::wstring_view(argv[1]) == L"--help") {
        print(usage);
        return 0;
    }
    auto fail = [&](const wstring& reason) {
        if (interactive)
            MessageBoxW(nullptr, reason.c_str(), L"BG3PT", MB_OK | MB_ICONERROR);
        else
            print(reason + L"\n", true);
        return 1;
    };
    try {
        if (check && argc != 3)
            return fail(usage);
        auto exe = interactive ? selectGame() : fs::absolute(argv[check ? 2 : 1]);
        if (exe.empty())
            return 0;
        if (_wcsicmp(exe.filename().c_str(), L"bg3.exe") || !fs::is_regular_file(exe))
            return fail(L"Choose the Vulkan game file bin\\bg3.exe.\n" + wstring(usage));
        auto dir = layerFolder();
        checkLayer(dir);
        if (check) {
            print(L"Found " + exe.native() + L" and BG3PT files in " + dir.native() + L"\n");
            return 0;
        }
        return launch(exe, dir, argc, argv);
    } catch (const wstring& reason) {
        return fail(reason);
    } catch (const fs::filesystem_error& e) {
        return fail(L"Could not access " + e.path1().native() + L". Check the path and permissions.");
    }
}
