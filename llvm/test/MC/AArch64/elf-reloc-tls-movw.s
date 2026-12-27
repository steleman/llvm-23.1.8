// RUN: llvm-mc -triple=aarch64-none-linux-gnu -filetype=obj %s -o %t.o
// RUN: llvm-readobj -r %t.o | FileCheck -check-prefix=OBJ %s
// RUN: llvm-objdump -d --no-show-raw-insn %t.o | FileCheck -check-prefix=DIS %s
// RUN: llvm-readelf -s %t.o | FileCheck -check-prefix=SYM %s
// RUN: llvm-mc -triple=aarch64-none-linux-gnu %s -o - | \
// RUN:   FileCheck -check-prefix=ASM %s
// RUN: not llvm-mc -triple=aarch64-none-linux-gnu_ilp32 -filetype=obj \
// RUN:   -o /dev/null %s 2>&1 | FileCheck -check-prefix=ILP32 %s

/// The MOVZ/MOVK forms of TLSDESC and of general-dynamic TLS, which address
/// the descriptor and the tls_index entry by their offset from the GOT base
/// (x19 here). The syntax is GNU as's.

        movz x0, #:tlsdesc_off_g1:var
        movk x0, #:tlsdesc_off_g0_nc:var
        .tlsdescldr var
        ldr  x1, [x19, x0]
        .tlsdescadd var
        add  x0, x19, x0
        .tlsdesccall var
        blr  x1

        movz x0, #:tlsgd_g1:var2
        movk x0, #:tlsgd_g0_nc:var2
        add  x0, x19, x0
        bl   __tls_get_addr

// ASM:      movz x0, #:tlsdesc_off_g1:var
// ASM-NEXT: movk x0, #:tlsdesc_off_g0_nc:var
// ASM-NEXT: .tlsdescldr var
// ASM-NEXT: ldr x1, [x19, x0]
// ASM-NEXT: .tlsdescadd var
// ASM-NEXT: add x0, x19, x0
// ASM-NEXT: .tlsdesccall var
// ASM-NEXT: blr x1
// ASM:      movz x0, #:tlsgd_g1:var2
// ASM-NEXT: movk x0, #:tlsgd_g0_nc:var2

/// The markers take no space: each relocation is at the instruction that
/// follows its directive.
// OBJ:      Relocations [
// OBJ-NEXT:   Section {{.*}} .rela.text {
// OBJ-NEXT:     0x0  R_AARCH64_TLSDESC_OFF_G1    var 0x0
// OBJ-NEXT:     0x4  R_AARCH64_TLSDESC_OFF_G0_NC var 0x0
// OBJ-NEXT:     0x8  R_AARCH64_TLSDESC_LDR       var 0x0
// OBJ-NEXT:     0xC  R_AARCH64_TLSDESC_ADD       var 0x0
// OBJ-NEXT:     0x10 R_AARCH64_TLSDESC_CALL      var 0x0
// OBJ-NEXT:     0x14 R_AARCH64_TLSGD_MOVW_G1     var2 0x0
// OBJ-NEXT:     0x18 R_AARCH64_TLSGD_MOVW_G0_NC  var2 0x0
// OBJ-NEXT:     0x20 R_AARCH64_CALL26 __tls_get_addr 0x0
// OBJ-NEXT:   }
// OBJ-NEXT: ]

/// The G1 relocations are applied to a MOVZ, as GNU as emits them. GNU ld
/// only patches the immediate field for these two relocations, so the
/// instruction must not be turned into a MOVN placeholder the way it is for
/// :gottprel_g1:.
// DIS:       0: movz x0, #0x0, lsl #16
// DIS-NEXT:  4: movk x0, #0x0
// DIS:      14: movz x0, #0x0, lsl #16
// DIS-NEXT: 18: movk x0, #0x0

// SYM-DAG: TLS GLOBAL DEFAULT UND var
// SYM-DAG: TLS GLOBAL DEFAULT UND var2

// ILP32: error: absolute MOV relocation is not supported in ILP32
