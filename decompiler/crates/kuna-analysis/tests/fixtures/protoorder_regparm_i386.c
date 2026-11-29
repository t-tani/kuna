/* gcc -m32 -O1 -mregparm=3 -fno-pic -fno-stack-protector -fno-asynchronous-unwind-tables
 *     -static -nostdlib -Wl,-e,_start -o protoorder_regparm_i386 protoorder_regparm_i386.c
 * GCC's i386 `-mregparm=3` (OpenWrt x86, the Linux kernel): the first three
 * integer arguments travel in eax, edx, ecx; the fourth and later on the
 * stack. The image says nothing about it — the model stays __cdecl. */
struct client { int fd; int state; char name[16]; };

__attribute__((noinline)) int client_state(struct client *c) { return c->state * 3 + c->fd; }
__attribute__((noinline)) int client_set(struct client *c, int st, int fd) { c->state = st; c->fd = fd; return st; }
__attribute__((noinline)) int client_log(struct client *c, int code, const char *msg, int extra) {
  c->name[0] = (char)code; c->name[1] = msg[0]; return extra + code;
}
int caller(struct client *c, int code) {
  int s = client_state(c);
  client_set(c, s + 1, code);
  return client_log(c, code, "hi", s);
}
void _start(void) {}
