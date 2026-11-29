/* gcc -m32 -O1 -fno-pic -fno-stack-protector -fno-asynchronous-unwind-tables
 *     -static -nostdlib -Wl,-e,_start -o vlastackargs_i386 vlastackargs_i386.c
 * A VLA moves the stack pointer by a run-time amount: every call after it
 * is entered at a stack pointer the frame cannot place (`sub esp, eax`). */
__attribute__((noinline)) int g(int a, int b, int c) { return a + b + c; }
__attribute__((noinline)) int h(char *p, int n) { p[0] = (char)n; return n; }
__attribute__((noinline)) int k(int x) { return x * 2; }
int f(int n, char *s) {
  if (n < 0) return g(1, 2, 3);
  char buf[n + 1];
  h(buf, n);
  if (buf[0] == 'x') return k(7);
  return buf[1] + g(n, 5, 6);
}
void _start(void) {}
