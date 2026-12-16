#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cwchar>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <future>
#include <fstream>
#include <filesystem>
#include <vector>
#include <functional>
#include <deque>
#include <unordered_map>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <pthread.h>
using DWORD=uint32_t;
using DWORD_PTR=uintptr_t;
struct LARGE_INTEGER {int64_t QuadPart;};
struct MEMORYSTATUSEX {size_t dwLength,ullAvailPhys,ullAvailPageFile;};
inline bool GlobalMemoryStatusEx(MEMORYSTATUSEX* m){
 std::ifstream f("/proc/meminfo");std::string k,u;size_t n;
 while(f>>k>>n>>u)if(k=="MemAvailable:"){m->ullAvailPhys=m->ullAvailPageFile=n*1024;return true;}
 return false;
}
inline void* VirtualAlloc(void*,size_t n,int,int){void*p=nullptr;return posix_memalign(&p,4096,n)?nullptr:p;}
inline void VirtualFree(void*p,int,int){free(p);}
constexpr int MEM_RESERVE=0,MEM_COMMIT=0,PAGE_READWRITE=0,MEM_RELEASE=0;
constexpr int TRUE=1,FALSE=0,FILE_SHARE_READ=0,FILE_FLAG_OVERLAPPED=0,FILE_FLAG_NO_BUFFERING=0,FILE_ATTRIBUTE_NORMAL=0,GENERIC_READ=0,GENERIC_WRITE=1,OPEN_EXISTING=0,CREATE_NEW=1,ERROR_IO_PENDING=997,WAIT_OBJECT_0=0,INFINITE=-1;
inline DWORD GetEnvironmentVariableA(const char*k,char* dst,DWORD n){
 auto v=getenv(k);if(!v)return 0;size_t l=strlen(v);if(l>=n)return l+1;memcpy(dst,v,l+1);return l;
}
inline DWORD GetEnvironmentVariableW(const wchar_t*k,wchar_t* dst,DWORD n){
 std::wstring key(k);auto v=getenv(std::string(key.begin(),key.end()).c_str());if(!v)return 0;
 auto w=std::filesystem::path(v).wstring();if(w.size()>=n)return w.size()+1;
 std::wmemcpy(dst,w.c_str(),w.size()+1);return w.size();
}
inline int GetCurrentProcess(){return 0;}
inline pthread_t GetCurrentThread(){return pthread_self();}
inline bool GetProcessAffinityMask(int,DWORD_PTR*a,DWORD_PTR*b){cpu_set_t s{};if(sched_getaffinity(0,sizeof(s),&s))return false;*a=0;for(int i=0;i<64;i++)if(CPU_ISSET(i,&s))*a|=1ULL<<i;*b=*a;return true;}
inline void SetThreadAffinityMask(pthread_t t,DWORD_PTR a){cpu_set_t s{};for(int i=0;i<64;i++)if(a&(1ULL<<i))CPU_SET(i,&s);pthread_setaffinity_np(t,sizeof(s),&s);}
struct QFile;
using HANDLE=QFile*;
constexpr HANDLE INVALID_HANDLE_VALUE=nullptr;
struct OVERLAPPED {HANDLE hEvent;DWORD Offset,OffsetHigh;};
HANDLE CreateFileW(const wchar_t*,int,int,void*,int,int,void*);
bool GetFileSizeEx(HANDLE,LARGE_INTEGER*);
HANDLE CreateEventW(void*,int,int,void*);
void CloseHandle(HANDLE);
void ResetEvent(HANDLE);
bool ReadFile(HANDLE,void*,DWORD,void*,OVERLAPPED*);
bool WriteFile(HANDLE,const void*,DWORD,DWORD*,void*);
bool HasOverlappedIoCompleted(OVERLAPPED*);
bool GetOverlappedResult(HANDLE,OVERLAPPED*,DWORD*,int);
int GetLastError();
DWORD WaitForMultipleObjects(int,HANDLE*,int,int);
size_t qalt_secondary_allocate(HANDLE);
struct SecondaryLoad {
    uint64_t position,bytes;
    const unsigned char* backing; // null only for immutable, disk-loaded slots
    unsigned char* device=nullptr;
};
void qalt_secondary(HANDLE,std::vector<SecondaryLoad>&);

uint64_t qalt_disk_bytes(HANDLE);
const unsigned char* qalt_secondary_lookup(HANDLE,uint64_t,uint64_t);
