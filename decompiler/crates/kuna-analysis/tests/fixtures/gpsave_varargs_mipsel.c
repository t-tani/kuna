#include <stdio.h>
#include <string.h>
char out[512];
__attribute__((noinline)) void rep(int n, const char *a, const char *b, const char *c, const char *d) {
    char buf[64];
    sprintf(buf, "<td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>%d", n, a, b, c, d, n);   /* n twice */
    strcpy(out, buf);
}
__attribute__((noinline)) char *cursor(char *p, int n, const char *a, const char *b, const char *c, const char *d) {
    p += sprintf(p, "<td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>%d", n, a, b, c, d, n);  /* cursor + repeated n */
    return p;
}
int main(int argc, char **argv) { rep(argc, argv[1], argv[2], argv[3], argv[4]); char *p = cursor(out, argc, argv[1], argv[2], argv[3], argv[4]); return p != out; }
