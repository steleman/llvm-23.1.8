// REQUIRES: aarch64
// RUN: rm -rf %t && split-file %s %t && cd %t
// RUN: llvm-mc -filetype=obj -triple=aarch64 asm -o a.o
// RUN: ld.lld --script lds --shared a.o -o a.so
// RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex a.so | FileCheck %s
// RUN: ld.lld --script lds --pie a.o -o a.pie
// RUN: llvm-objdump -d --no-show-raw-insn --print-imm-hex a.pie | FileCheck %s

/// Position independent thunks reach a destination that is more than 4GiB
/// away, which the large code model allows, with a 64-bit PC-relative
/// displacement instead of ADRP. A destination within 4GiB keeps the ADRP
/// form.

//--- asm
 .section .text_low, "ax", %progbits
 .globl low
 .hidden low
 .type low, %function
low:
 bl mid
 bl high
 ret
// CHECK:      <low>:
// CHECK-NEXT:        0: bl 0xc <__AArch64ADRPThunk_mid>
// CHECK-NEXT:        4: bl 0x18 <__AArch64ADRPThunk_high>
// CHECK-NEXT:           ret

/// 256MiB away: ADRP.
// CHECK:      <__AArch64ADRPThunk_mid>:
// CHECK-NEXT:        c: adrp x16, 0x10000000
// CHECK-NEXT:           add  x16, x16, #0x0
// CHECK-NEXT:           br   x16

/// 12GiB away: 0x18 + 0x2ffffffe8 = 0x300000000.
// CHECK:      <__AArch64ADRPThunk_high>:
// CHECK-NEXT:       18: adr  x16, 0x18
// CHECK-NEXT:           movz x17, #0x0, lsl #48
// CHECK-NEXT:           movk x17, #0x2, lsl #32
// CHECK-NEXT:           movk x17, #0xffff, lsl #16
// CHECK-NEXT:           movk x17, #0xffe8
// CHECK-NEXT:           add  x16, x16, x17
// CHECK-NEXT:           br   x16

 .section .text_mid, "ax", %progbits
 .globl mid
 .hidden mid
 .type mid, %function
mid:
 ret

 .section .text_high, "ax", %progbits
 .globl high
 .hidden high
 .type high, %function
high:
 bl low
 ret
// CHECK:      <high>:
// CHECK-NEXT: 300000000: bl 0x300000008 <__AArch64ADRPThunk_low>
// CHECK-NEXT:            ret

/// A negative displacement: 0x300000008 + 0xfffffffcfffffff8 = 0x0.
// CHECK:      <__AArch64ADRPThunk_low>:
// CHECK-NEXT: 300000008: adr  x16, 0x300000008
// CHECK-NEXT:            mov  x17, #-0x1000000000000
// CHECK-NEXT:            movk x17, #0xfffc, lsl #32
// CHECK-NEXT:            movk x17, #0xffff, lsl #16
// CHECK-NEXT:            movk x17, #0xfff8
// CHECK-NEXT:            add  x16, x16, x17
// CHECK-NEXT:            br   x16

//--- lds
PHDRS {
  low PT_LOAD FLAGS(0x1 | 0x4);
  mid PT_LOAD FLAGS(0x1 | 0x4);
  high PT_LOAD FLAGS(0x1 | 0x4);
  dynamic PT_DYNAMIC;
  rw PT_LOAD FLAGS(0x2 | 0x4);
}
SECTIONS {
  .text_low 0x0 : { *(.text_low) } :low
  .text_mid 0x10000000 : { *(.text_mid) } :mid
  .text_high 0x300000000 : { *(.text_high) } :high
  .dynamic : { *(.dynamic) } :rw :dynamic
}
