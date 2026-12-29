def var(name,P,W,A,S,vw,va,vs,blocks):
    s='#include <riscv_vector.h>\n#include <stddef.h>\n#include <stdint.h>\n#define MOEV_PANEL_COLS %d\n#define MOEV_W %s\n#define MOEV_A %s\n#define MOEV_S %s\n#define MOEV_VW %s\n#define MOEV_VA %s\n#define MOEV_VS %s\n'%(P,W,A,S,vw,va,vs)
    for b in blocks: s+='#define MOEV_TOKENS %d\n#include "kernels/panel_i8_block.inc"\n'%b
    sig='void %s(const int8_t *p,size_t c,size_t d,const int8_t *x,size_t xs,size_t n,int32_t *o,size_t os)'%name
    s+=sig+';\n'+sig+'{size_t t=0;\n'
    for b in sorted(blocks,reverse=True): s+='for(;t+%d<=n;t+=%d)block_%d(p,c,d,x+t*xs,xs,o+t*os,os);\n'%(b,b,b)
    open('firmware/%s.c'%name,'w').write(s+'}\n')
def L(W,A,S): return (W,A,S,'vint8%s_t'%W,'vint16%s_t'%A,'vint32%s_t'%S)
var('n32',32,*L('m1','m2','m4'),[1,4])
var('n64',64,*L('m2','m4','m8'),[1,2])
var('w64',64,*L('mf2','m1','m2'),[1,8])
var('w128',128,*L('m1','m2','m4'),[1,4])
var('w256',256,*L('m2','m4','m8'),[1,2])
