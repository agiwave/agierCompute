/**
 * @file engine_backend.c
 * @brief Backend loading and management
 */
#include "engine_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
    #include <windows.h>
#else
    #include <dirent.h>
    #include <unistd.h>
#endif

/* Global engine state definition */
engine_state_t g_engine = {0};

/* 确保互斥锁已初始化 */
static void engine_ensure_mutex(void) {
    if (!g_engine.mutex_initialized) {
        ACE_MUTEX_INIT(g_engine.mutex);
        g_engine.mutex_initialized = 1;
    }
}

void engine_load_backend(const char* path) {
    engine_ensure_mutex();
    ACE_MUTEX_LOCK(g_engine.mutex);
    
    if (g_engine.count >= MAX_BACKENDS) {
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }

    DYNLIB h = LOAD_LIB(path);
    if (!h) {
#ifdef _WIN32
        printf("[ACE] Failed to load: %s (error=%lu)\n", path, GetLastError());
#else
        printf("[ACE] Failed to load: %s (%s)\n", path, dlerror());
#endif
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }

    typedef ace_backend_info_t* (*get_backend_fn)(void);
    typedef ace_backend_ops_t* (*get_ops_fn)(void);

    get_backend_fn get_backend = (get_backend_fn)GET_SYM(h, "ace_get_backend");
    get_ops_fn get_ops = (get_ops_fn)GET_SYM(h, "ace_get_backend_ops");

    if (!get_backend) get_backend = (get_backend_fn)GET_SYM(h, "ace_backend_info");
    if (!get_backend) {
        CLOSE_LIB(h);
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }

    ace_backend_info_t* info = get_backend();
    if (!info) {
        CLOSE_LIB(h);
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }

    /* 检查是否已加载 */
    for (int i = 0; i < g_engine.count; i++) {
        if (g_engine.list[i].info->type == info->type) {
            CLOSE_LIB(h);
            ACE_MUTEX_UNLOCK(g_engine.mutex);
            return;
        }
    }

    ace_backend_ops_t* ops = get_ops ? get_ops() : NULL;
    if (!ops) {
        CLOSE_LIB(h);
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }

    /* 可选：后端导出扩展 ops 注册入口（ace_runtime.h 能力） */
    typedef void (*init_extra_fn)(void);
    init_extra_fn init_extra = (init_extra_fn)GET_SYM(h, "ace_backend_init_extra");
    if (init_extra) init_extra();

    if (ops->init) {
        ace_error_t err = ops->init(info);
        if (err != 0) {
            CLOSE_LIB(h);
            ACE_MUTEX_UNLOCK(g_engine.mutex);
            return;
        }
    }

    printf("[ACE] Loaded: %s\n", info->name);

    g_engine.list[g_engine.count].info = info;
    g_engine.list[g_engine.count].ops = *ops;
    g_engine.list[g_engine.count].handle = h;
    g_engine.list[g_engine.count].inited = 1;
    g_engine.count++;
    
    ACE_MUTEX_UNLOCK(g_engine.mutex);
}

#ifdef _WIN32
void engine_scan_dir(const char* dir) {
    /* MinGW 构建的 DLL 带 lib 前缀，MSVC 不带；两种命名都要扫描 */
    const char* patterns[2] = { "%s\\ace_be_*.dll", "%s\\libace_be_*.dll" };
    for (int p = 0; p < 2; p++) {
        char pattern[MAX_PATH];
        WIN32_FIND_DATAA fd;
        HANDLE h;
        snprintf(pattern, sizeof(pattern), patterns[p], dir);
        h = FindFirstFileA(pattern, &fd);
        if (h == INVALID_HANDLE_VALUE) continue;
        do {
            char path[MAX_PATH];
            snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
            engine_load_backend(path);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
}
#else
void engine_scan_dir(const char* dir) {
    DIR* d = opendir(dir);
    if (!d) return;

    struct dirent* entry;
    while ((entry = readdir(d)) != NULL) {
        const char* name = entry->d_name;
        int is_backend = 0;

        if (strncmp(name, "ace_be_", 7) == 0) is_backend = 1;
        else if (strncmp(name, "libace_be_", 10) == 0) is_backend = 1;

        if (is_backend) {
            const char* ext = strrchr(name, '.');
            if (ext && strcmp(ext, ".so") == 0) {
                char path[1024];
                snprintf(path, sizeof(path), "%s/%s", dir, name);
                printf("[ACE] Found backend: %s\n", path);
                engine_load_backend(path);
            }
        }
    }
    closedir(d);
}
#endif

void engine_auto_init(void) {
    engine_ensure_mutex();
    ACE_MUTEX_LOCK(g_engine.mutex);
    
    if (g_engine.inited || g_engine.auto_init_attempted) {
        ACE_MUTEX_UNLOCK(g_engine.mutex);
        return;
    }
    g_engine.auto_init_attempted = 1;
    
    ACE_MUTEX_UNLOCK(g_engine.mutex);

    /* 首先检查环境变量指定的后端目录 */
    const char* backend_dir = getenv("ACE_BACKEND_DIR");
    if (backend_dir) {
        engine_scan_dir(backend_dir);
    }

#ifdef _WIN32
    char exe_path[MAX_PATH];
    GetModuleFileNameA(NULL, exe_path, MAX_PATH);
    char* last_slash = strrchr(exe_path, '\\');
    if (last_slash) {
        *last_slash = '\0';
        engine_scan_dir(exe_path);
        char sibling_lib[MAX_PATH];
        snprintf(sibling_lib, sizeof(sibling_lib), "%s\\..\\lib", exe_path);
        engine_scan_dir(sibling_lib);
        snprintf(sibling_lib, sizeof(sibling_lib), "%s\\..\\bin", exe_path);
        engine_scan_dir(sibling_lib);
    }
#else
    char exe_path[1024] = {0};
    ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (len > 0) {
        exe_path[len] = '\0';
        char* last_slash = strrchr(exe_path, '/');
        if (last_slash) {
            *last_slash = '\0';
            /* 优先搜索可执行文件所在目录及其同级 lib/bin（构建树布局） */
            engine_scan_dir(exe_path);
            char sibling_lib[1200];
            snprintf(sibling_lib, sizeof(sibling_lib), "%s/../lib", exe_path);
            engine_scan_dir(sibling_lib);
            snprintf(sibling_lib, sizeof(sibling_lib), "%s/../bin", exe_path);
            engine_scan_dir(sibling_lib);
        }
    }

    /* 搜索标准安装目录 */
    const char* std_dirs[] = {
        "./lib", "./bin",
        "../lib", "../bin",
        "/usr/lib", "/usr/lib64",
        "/usr/local/lib", "/usr/local/lib64",
        NULL
    };

    for (int i = 0; std_dirs[i] != NULL; i++) {
        engine_scan_dir(std_dirs[i]);
    }
#endif

    /* 最后搜索当前目录 */
    engine_scan_dir(".");

    g_engine.inited = 1;
}

backend_entry_t* engine_find_backend(ace_device_type_t type) {
    engine_ensure_mutex();
    ACE_MUTEX_LOCK(g_engine.mutex);
    
    backend_entry_t* result = NULL;
    for (int i = 0; i < g_engine.count; i++) {
        if (g_engine.list[i].info->type == (ace_backend_device_type_t)type) {
            result = &g_engine.list[i];
            break;
        }
    }
    
    ACE_MUTEX_UNLOCK(g_engine.mutex);
    return result;
}
