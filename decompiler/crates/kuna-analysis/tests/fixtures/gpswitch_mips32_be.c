/* gpswitch_mips32_be: a PIC static MIPS32 BE executable whose `dispatch`
 * switches through a gp-relative jump table (`.gpword` entries, `jr` on
 * `entry + gp`) whose address it loads from a `.got` slot the linker
 * resolved: the shape glibc's `vfscanf` has in a `-static -mabicalls` link.
 *
 *   mips-linux-gnu-gcc -EB -O2 -fPIC -mabicalls -mno-shared=no -static -nostdlib \
 *     -fno-toplevel-reorder -fno-inline -Wl,--build-id=none -Wl,-z,max-page-size=0x1000 \
 *     -Wl,-e,_start -o gpswitch_mips32_be gpswitch_mips32_be.c
 *   mips-linux-gnu-strip --strip-all gpswitch_mips32_be
 *
 * (Ubuntu gcc 13.3.0, binutils 2.42.)  Each case is a different call so the
 * bodies are code the recursive descent reaches only through the table.
 */

int sink_a(int);
int sink_b(int);
int sink_c(int);
int sink_d(int);
int sink_e(int);
int sink_f(int);
int sink_g(int);

int dispatch(int c, int v)
{
    switch (c) {
    case 0:
        return sink_a(v + 1);
    case 1:
        return sink_b(v * 3);
    case 2:
        return sink_c(v - 7);
    case 3:
        return sink_d(v ^ 0x55);
    case 4:
        return sink_e(v << 2);
    case 5:
        return sink_f(v >> 1);
    case 6:
        return sink_g(v | 0x80);
    }
    return -1;
}

__attribute__((noinline)) int sink_a(int v) { return v + 10; }
__attribute__((noinline)) int sink_b(int v) { return v + 20; }
__attribute__((noinline)) int sink_c(int v) { return v + 30; }
__attribute__((noinline)) int sink_d(int v) { return v + 40; }
__attribute__((noinline)) int sink_e(int v) { return v + 50; }
__attribute__((noinline)) int sink_f(int v) { return v + 60; }
__attribute__((noinline)) int sink_g(int v) { return v + 70; }

void _start(void)
{
    volatile int *p = (volatile int *)0x1000;
    *p = dispatch(p[1], p[2]);
    for (;;) {
    }
}
