# REQUIRES: aarch64
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=aarch64 a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 so.s -o so.o
# RUN: ld.lld -shared so.o -soname=so -o so.so

## -z large-plt generates PLT entries that compute the address of their
## .got.plt slot from a 64-bit PC-relative displacement, so .got.plt may be
## more than 4GiB away from .plt. Here it is almost 12GiB away.

# RUN: ld.lld -pie a.o so.so -z large-plt -T far.lds -o large
# RUN: llvm-readelf -S -r large | FileCheck --check-prefix=SEC %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex -j .plt -j .iplt large \
# RUN:   | FileCheck --check-prefix=LARGE %s
# RUN: llvm-objdump -s -j .got.plt large | FileCheck --check-prefix=GOTPLT %s

## The header is 48 bytes and an entry 32 bytes.
# SEC:      .plt     PROGBITS 0000000000020000 {{.*}} 000070 00 AX{{.*}} 16
# SEC-NEXT: .iplt    PROGBITS 0000000000020070 {{.*}} 000020 00 AX{{.*}} 16
# SEC:      .got.plt PROGBITS 0000000300000000 {{.*}} 000030 00 WA

# SEC:      0000000300000028 {{.*}} R_AARCH64_IRELATIVE
# SEC:      0000000300000018 {{.*}} R_AARCH64_JUMP_SLOT {{.*}} foo + 0
# SEC-NEXT: 0000000300000020 {{.*}} R_AARCH64_JUMP_SLOT {{.*}} bar + 0

## The header leaves &.got.plt[2] in x16:
## 0x20004 + 0x2fffe000c = 0x300000010.
# LARGE:      <.plt>:
# LARGE-NEXT:   20000: stp  x16, x30, [sp, #-0x10]!
# LARGE-NEXT:   20004: adr  x16, 0x20004
# LARGE-NEXT:   20008: movz x17, #0x0, lsl #48
# LARGE-NEXT:   2000c: movk x17, #0x2, lsl #32
# LARGE-NEXT:   20010: movk x17, #0xfffe, lsl #16
# LARGE-NEXT:   20014: movk x17, #0xc
# LARGE-NEXT:   20018: add  x16, x16, x17
# LARGE-NEXT:   2001c: ldr  x17, [x16]
# LARGE-NEXT:   20020: br   x17
# LARGE-NEXT:   20024: nop
# LARGE-NEXT:   20028: nop
# LARGE-NEXT:   2002c: nop
## foo: 0x20030 + 0x2fffdffe8 = 0x300000018 = &.got.plt[3].
# LARGE-NEXT:   20030: adr  x16, 0x20030
# LARGE-NEXT:   20034: movz x17, #0x0, lsl #48
# LARGE-NEXT:   20038: movk x17, #0x2, lsl #32
# LARGE-NEXT:   2003c: movk x17, #0xfffd, lsl #16
# LARGE-NEXT:   20040: movk x17, #0xffe8
# LARGE-NEXT:   20044: add  x16, x16, x17
# LARGE-NEXT:   20048: ldr  x17, [x16]
# LARGE-NEXT:   2004c: br   x17
## bar: 0x20050 + 0x2fffdffd0 = 0x300000020 = &.got.plt[4].
# LARGE-NEXT:   20050: adr  x16, 0x20050
# LARGE-NEXT:   20054: movz x17, #0x0, lsl #48
# LARGE-NEXT:   20058: movk x17, #0x2, lsl #32
# LARGE-NEXT:   2005c: movk x17, #0xfffd, lsl #16
# LARGE-NEXT:   20060: movk x17, #0xffd0
# LARGE-NEXT:   20064: add  x16, x16, x17
# LARGE-NEXT:   20068: ldr  x17, [x16]
# LARGE-NEXT:   2006c: br   x17
## The ifunc: 0x20070 + 0x2fffdffb8 = 0x300000028, the IRELATIVE slot.
# LARGE:      <.iplt>:
# LARGE-NEXT:   20070: adr  x16, 0x20070
# LARGE-NEXT:   20074: movz x17, #0x0, lsl #48
# LARGE-NEXT:   20078: movk x17, #0x2, lsl #32
# LARGE-NEXT:   2007c: movk x17, #0xfffd, lsl #16
# LARGE-NEXT:   20080: movk x17, #0xffb8
# LARGE-NEXT:   20084: add  x16, x16, x17
# LARGE-NEXT:   20088: ldr  x17, [x16]
# LARGE-NEXT:   2008c: br   x17

## The lazy binding entries of .got.plt still point to the PLT header.
# GOTPLT:      300000000 00000000 00000000 00000000 00000000
# GOTPLT-NEXT: 300000010 00000000 00000000 00000200 00000000
# GOTPLT-NEXT: 300000020 00000200 00000000 00000000 00000000

## With pointer authentication an entry is 40 bytes: the authentication goes
## between the load and the branch, as in the default PLT.
# RUN: ld.lld -pie a.o so.so -z large-plt -z pac-plt -T far.lds -o pac 2>&1 \
# RUN:   | FileCheck --check-prefix=PACWARN %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex -j .plt -j .iplt pac \
# RUN:   | FileCheck --check-prefix=PAC %s

# PACWARN: warning: a.o: -z pac-plt: file does not have GNU_PROPERTY_AARCH64_FEATURE_1_PAC property

# PAC:        20020: br   x17
# PAC-NEXT:   20024: nop
# PAC-NEXT:   20028: nop
# PAC-NEXT:   2002c: nop
# PAC-NEXT:   20030: adr  x16, 0x20030
# PAC-NEXT:   20034: movz x17, #0x0, lsl #48
# PAC-NEXT:   20038: movk x17, #0x2, lsl #32
# PAC-NEXT:   2003c: movk x17, #0xfffd, lsl #16
# PAC-NEXT:   20040: movk x17, #0xffe8
# PAC-NEXT:   20044: add  x16, x16, x17
# PAC-NEXT:   20048: ldr  x17, [x16]
# PAC-NEXT:   2004c: autia1716
# PAC-NEXT:   20050: br   x17
# PAC-NEXT:   20054: nop
# PAC-NEXT:   20058: adr  x16, 0x20058
# PAC:        <.iplt>:
# PAC-NEXT:   20080: adr  x16, 0x20080
# PAC:        2009c: autia1716
# PAC-NEXT:   200a0: br   x17
# PAC-NEXT:   200a4: nop

## With BTI the header starts with a landing pad, and so does an entry whose
## address may be taken, here the one of the ifunc.
# RUN: ld.lld -pie a.o so.so -z large-plt -z force-bti -T far.lds -o bti 2>&1 \
# RUN:   | FileCheck --check-prefix=BTIWARN %s
# RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex -j .plt -j .iplt bti \
# RUN:   | FileCheck --check-prefix=BTI %s

# BTIWARN: warning: a.o: -z force-bti: file does not have GNU_PROPERTY_AARCH64_FEATURE_1_BTI property

## 0x20008 + 0x2fffe0008 = 0x300000010.
# BTI:        <.plt>:
# BTI-NEXT:   20000: bti  c
# BTI-NEXT:   20004: stp  x16, x30, [sp, #-0x10]!
# BTI-NEXT:   20008: adr  x16, 0x20008
# BTI-NEXT:   2000c: movz x17, #0x0, lsl #48
# BTI-NEXT:   20010: movk x17, #0x2, lsl #32
# BTI-NEXT:   20014: movk x17, #0xfffe, lsl #16
# BTI-NEXT:   20018: movk x17, #0x8
# BTI-NEXT:   2001c: add  x16, x16, x17
# BTI-NEXT:   20020: ldr  x17, [x16]
# BTI-NEXT:   20024: br   x17
# BTI-NEXT:   20028: nop
# BTI-NEXT:   2002c: nop
# BTI-NEXT:   20030: adr  x16, 0x20030
# BTI:        2004c: br   x17
# BTI-NEXT:   20050: nop
# BTI-NEXT:   20054: nop
# BTI-NEXT:   20058: adr  x16, 0x20058
## 0x20084 + 0x2fffdffa4 = 0x300000028.
# BTI:        <.iplt>:
# BTI-NEXT:   20080: bti  c
# BTI-NEXT:   20084: adr  x16, 0x20084
# BTI-NEXT:   20088: movz x17, #0x0, lsl #48
# BTI-NEXT:   2008c: movk x17, #0x2, lsl #32
# BTI-NEXT:   20090: movk x17, #0xfffd, lsl #16
# BTI-NEXT:   20094: movk x17, #0xffa4
# BTI-NEXT:   20098: add  x16, x16, x17
# BTI-NEXT:   2009c: ldr  x17, [x16]
# BTI-NEXT:   200a0: br   x17
# BTI-NEXT:   200a4: nop

## Without the option the default PLT cannot reach .got.plt.
# RUN: not ld.lld -pie a.o so.so -T far.lds -o /dev/null 2>&1 \
# RUN:   | FileCheck --check-prefix=ERR %s
# RUN: not ld.lld -pie a.o so.so -z large-plt -z nolarge-plt -T far.lds \
# RUN:   -o /dev/null 2>&1 | FileCheck --check-prefix=ERR %s

# ERR: error: .got.plt is more than 4GiB away from .plt; PLT entries cannot reach it (use -z large-plt)

## A displacement below 4GiB uses the same entries.
# RUN: ld.lld -pie a.o so.so -z large-plt -o near
# RUN: llvm-objdump -d --no-show-raw-insn -j .plt near \
# RUN:   | FileCheck --check-prefix=NEAR %s

# NEAR:      stp  x16, x30,
# NEAR-NEXT: adr  x16,
# NEAR-NEXT: movz x17, #0x0, lsl #48
# NEAR-NEXT: movk x17, #0x0, lsl #32
# NEAR-NOT:  adrp

#--- a.s
.globl _start
.type _start, %function
_start:
  bl foo
  bl bar
  bl ifn
  ret

.type ifn, %gnu_indirect_function
ifn:
  ret

#--- so.s
.globl foo, bar
.type foo, %function
.type bar, %function
foo:
bar:
  ret

#--- far.lds
SECTIONS {
  . = 0x10000; .text : { *(.text) }
  . = 0x20000; .plt : { *(.plt) }
  .iplt : { *(.iplt) }
  . = 0x300000000; .got.plt : { *(.got.plt) }
}
