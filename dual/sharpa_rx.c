// Process-local Wave SE 5.0.11 receive guard. Install BEFORE bind so no
// foreign datagram can enter the SDK receive queue, including on reconnect.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <linux/filter.h>
#include <net/if.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>

static int (*system_bind)(int, const struct sockaddr *, socklen_t);
static char device[IFNAMSIZ];
static char serial[2][12];
static atomic_uint ports;

__attribute__((constructor)) static void init(void) {
    system_bind = dlsym(RTLD_NEXT, "bind");
}

int wave_configure(const char *nic, const char *left, const char *right) {
    if (!system_bind || *device || !*nic || strlen(nic) >= sizeof device ||
        !if_nametoindex(nic) || strlen(left) != 12 || strlen(right) != 12 ||
        !strcmp(left, right)) return -1;
    memcpy(serial[0], left, 12);
    memcpy(serial[1], right, 12);
    strcpy(device, nic);
    return 0;
}

unsigned wave_bound(void) {
    return atomic_load(&ports);
}

// On a Linux UDP socket the classic socket filter sees the 8-byte UDP
// header followed by the Wave payload. Its 12 ASCII SN bytes start at +8.
static int filter_joint(int fd, const char *sn) {
    uint32_t words[3];
    memcpy(words, sn, sizeof words);
    struct sock_filter code[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_LEN, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 8 + 348, 0, 9),
        BPF_STMT(BPF_LD | BPF_H | BPF_ABS, 8),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0xbbee, 0, 7),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 16),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ntohl(words[0]), 0, 5),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 20),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ntohl(words[1]), 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 24),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, ntohl(words[2]), 0, 1),
        BPF_STMT(BPF_RET | BPF_K, UINT32_MAX),
        BPF_STMT(BPF_RET | BPF_K, 0),
    };
    struct sock_fprog prog = {sizeof code / sizeof code[0], code};
    if (setsockopt(fd, SOL_SOCKET, SO_ATTACH_FILTER, &prog, sizeof prog)) return -1;
    int lock = 1;
    return setsockopt(fd, SOL_SOCKET, SO_LOCK_FILTER, &lock, sizeof lock);
}

int bind(int fd, const struct sockaddr *addr, socklen_t len) {
    if (!system_bind) { errno = ENOSYS; return -1; }
    if (!*device || !addr || len < sizeof(struct sockaddr_in) || addr->sa_family != AF_INET)
        return system_bind(fd, addr, len);
    int port = ntohs(((const struct sockaddr_in *)addr)->sin_port);
    if (port != 50000 && port != 50010 && port != 54321)
        return system_bind(fd, addr, len);
    int type;
    socklen_t size = sizeof type;
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &size)) return -1;
    if (type != SOCK_DGRAM) return system_bind(fd, addr, len);
    int slot = port == 50000 ? 0 : port == 50010 ? 1 : 2;
    if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, device, strlen(device) + 1) ||
        (slot < 2 && filter_joint(fd, serial[slot]))) {
        int error = errno;
        fprintf(stderr, "Wave RX guard failed on %s:%d: %s\n",device,port,strerror(error));
        errno = error;
        return -1;
    }
    int result = system_bind(fd, addr, len);
    if (!result) {
        atomic_fetch_or(&ports, 1u << slot);
        fprintf(stderr, "Wave RX bound %s:%d %.12s\n", device, port,
                slot < 2 ? serial[slot] : "heartbeat");
    }
    return result;
}

// Passive preflight sockets must never satisfy the real SDK bind check.
void wave_reset_joints(void) {
    atomic_fetch_and(&ports, 4u);
}
