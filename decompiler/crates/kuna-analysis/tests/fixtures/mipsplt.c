/* Two objects of one MIPS o32 executable: PART 1 is non-PIC (-mno-abicalls
 * -fno-pic) and calls its imports with `jal`, so the linker gives each a PLT
 * entry and an R_MIPS_JUMP_SLOT; PART 2 is PIC (-fPIC -mabicalls) and calls
 * through `lw t9,%call16(sym)(gp)`, so each import it names owns a slot of the
 * global GOT window. `foo` is called from both, `bar` has its address taken in
 * PART 1, `baz` and `qux` are PIC-only (`qux` address-taken), `hook` is a weak
 * reference and `gvar` an imported object. PART 3 is a self-contained static
 * PIC program. The imports live in mipsplt_lib.c. */
extern int foo(int);
extern int bar(int);
extern int baz(int);
extern int qux(int);
extern int gvar;
extern int hook(int) __attribute__((weak));
#if PART == 1
int (*fp)(int) = bar;
int nonpic(int x) { if (hook) x += hook(x); return foo(x) + bar(x); }
int __start(int x) { return nonpic(x); }
#elif PART == 2
int (*gp2)(int) = qux;
int pic(int x) {
    int r = foo(x) + baz(x) + gvar + qux(x);
    if (hook) r += hook(x);
    return r;
}
#else
static int counter;
int sfoo(int x) { return x + 1; }
int sbar(int x) { counter += x; return sfoo(x) + counter; }
int __start(int x) { return sbar(x) + sfoo(x); }
#endif
