# REQUIRES: aarch64
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=aarch64 use.s -o use.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 def.s -o def.o
# RUN: ld.lld -shared def.o -soname=def.so -o def.so

## The MOVZ/MOVK forms of TLSDESC and general-dynamic, used by the large code
## model. They address the descriptor and the tls_index entry by their offset
## from the GOT base, which is in x19 here, instead of with ADRP. The
## relocations are written with .reloc because the assembler has no operators
## for them.

## In a shared object: G(GTLSDESC(a)) - GOT = 0 and G(GTLSIDX(b)) - GOT = 0x10.
# RUN: ld.lld -shared use.o def.o -o shared.so
# RUN: llvm-readelf -S -r shared.so | FileCheck --check-prefix=SHARED-REL %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex shared.so \
# RUN:   | FileCheck --check-prefix=SHARED %s

# SHARED-REL:      .got PROGBITS [[#%x,GOT:]] {{.*}} 000020 00 WA
# SHARED-REL:      [[#GOT]]      {{.*}} R_AARCH64_TLSDESC      {{.*}} a + 0
# SHARED-REL-NEXT: [[#GOT+0x10]] {{.*}} R_AARCH64_TLS_DTPMOD64 {{.*}} b + 0
# SHARED-REL-NEXT: [[#GOT+0x18]] {{.*}} R_AARCH64_TLS_DTPREL64 {{.*}} b + 0

# SHARED:      <_start>:
# SHARED-NEXT:   movz x0, #0x0, lsl #16
# SHARED-NEXT:   movk x0, #0x0
# SHARED-NEXT:   ldr  x1, [x19, x0]
# SHARED-NEXT:   add  x0, x19, x0
# SHARED-NEXT:   blr  x1
# SHARED-NEXT:   movz x0, #0x0, lsl #16
# SHARED-NEXT:   movk x0, #0x10
# SHARED-NEXT:   add  x0, x19, x0
# SHARED-NEXT:   bl   {{.*}} <__tls_get_addr@plt>

## In an executable with the variables defined in it, TLSDESC is optimized to
## local-exec: tp + 0x10 (TCB) + 8 = tp + 0x18. General-dynamic is kept, with
## a tls_index of module 1 and offset 0x10 filled in at link time.
# RUN: ld.lld -pie use.o def.o -o le
# RUN: llvm-readelf -r le | FileCheck --check-prefix=NOREL %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex le \
# RUN:   | FileCheck --check-prefix=LE %s
# RUN: llvm-objdump -s -j .got le | FileCheck --check-prefix=LE-GOT %s
# RUN: ld.lld use.o def.o -o le.static
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex le.static \
# RUN:   | FileCheck --check-prefix=LE %s

# NOREL: There are no relocations in this file.

# LE:      <_start>:
# LE-NEXT:   movz x0, #0x0, lsl #32
# LE-NEXT:   movk x0, #0x0, lsl #16
# LE-NEXT:   movk x0, #0x18
# LE-NEXT:   nop
# LE-NEXT:   nop
# LE-NEXT:   movz x0, #0x0, lsl #16
# LE-NEXT:   movk x0, #0x0
# LE-NEXT:   add  x0, x19, x0
# LE-NEXT:   bl   {{.*}} <__tls_get_addr>

# LE-GOT: 01000000 00000000 10000000 00000000

## In an executable with the variables defined in a shared object, TLSDESC is
## optimized to the MOVZ/MOVK form of initial-exec: the load now goes to x0
## and reads the tp offset from the GOT entry at offset 0.
# RUN: ld.lld -pie use.o def.so -o ie
# RUN: llvm-readelf -S -r ie | FileCheck --check-prefix=IE-REL %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex ie \
# RUN:   | FileCheck --check-prefix=IE %s

# IE-REL:      .got PROGBITS [[#%x,GOT:]] {{.*}} 000018 00 WA
# IE-REL:      [[#GOT]]      {{.*}} R_AARCH64_TLS_TPREL64  {{.*}} a + 0
# IE-REL-NEXT: [[#GOT+0x8]]  {{.*}} R_AARCH64_TLS_DTPMOD64 {{.*}} b + 0
# IE-REL-NEXT: [[#GOT+0x10]] {{.*}} R_AARCH64_TLS_DTPREL64 {{.*}} b + 0

# IE:      <_start>:
# IE-NEXT:   movz x0, #0x0, lsl #16
# IE-NEXT:   movk x0, #0x0
# IE-NEXT:   ldr  x0, [x19, x0]
# IE-NEXT:   nop
# IE-NEXT:   nop
# IE-NEXT:   movz x0, #0x0, lsl #16
# IE-NEXT:   movk x0, #0x8
# IE-NEXT:   add  x0, x19, x0
# IE-NEXT:   bl   {{.*}} <__tls_get_addr>

#--- use.s
.globl _start
_start:
  .reloc ., R_AARCH64_TLSDESC_OFF_G1, a
  movz x0, #0, lsl #16
  .reloc ., R_AARCH64_TLSDESC_OFF_G0_NC, a
  movk x0, #0
  .reloc ., R_AARCH64_TLSDESC_LDR, a
  ldr x1, [x19, x0]
  .reloc ., R_AARCH64_TLSDESC_ADD, a
  add x0, x19, x0
  .reloc ., R_AARCH64_TLSDESC_CALL, a
  blr x1

  .reloc ., R_AARCH64_TLSGD_MOVW_G1, b
  movz x0, #0, lsl #16
  .reloc ., R_AARCH64_TLSGD_MOVW_G0_NC, b
  movk x0, #0
  add x0, x19, x0
  bl __tls_get_addr
  nop
  ret

.globl __tls_get_addr
.type __tls_get_addr, %function
__tls_get_addr:
  ret

#--- def.s
.globl a, b
.section .tbss,"awT",@nobits
.zero 8
a:
.zero 8
b:
.zero 8
