; RUN: llc -mtriple=aarch64-linux-gnu -code-model=large -relocation-model=pic \
; RUN:   -o - %s | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -code-model=large -relocation-model=pic \
; RUN:   -O0 -global-isel -o - %s | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -code-model=large -relocation-model=pic \
; RUN:   -aarch64-elf-ldtls-generation=1 -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefix=LD

; All TLS models work under the large PIC code model.
;
; Local-exec needs nothing special: its TPREL sequence is computed off the
; thread pointer and never uses ADRP. Its 24-bit reach bounds the TLS block,
; not the image, which is the same limit the small code model has.
;
; Initial-exec uses the MOVZ/MOVK form of GOTTPREL to build the offset of the
; symbol's GOT entry from the GOT base, then indexes the GOT base with it. Only
; two chunks are defined by the ABI, so the GOT is bounded at 4GB; the image as
; a whole is not.
;
; General-dynamic, and local-dynamic which is lowered to it, use the MOVZ/MOVK
; form of TLSDESC: the descriptor is addressed by its offset from the GOT base
; too. Linkers optimize that sequence by rewriting the instructions the
; .tlsdesc* directives mark, so its registers (x0, x1) and its order are fixed.

@le = dso_local thread_local(localexec) global i32 0
@ie = external thread_local(initialexec) global i32

define i32 @local_exec() {
; CHECK-LABEL: local_exec:
; CHECK:         mrs [[TP:x[0-9]+]], TPIDR_EL0
; CHECK:         add {{x[0-9]+}}, [[TP]], :tprel_hi12:.Lle$local
; CHECK:         add {{x[0-9]+}}, {{x[0-9]+}}, :tprel_lo12_nc:.Lle$local
  %v = load i32, ptr @le
  ret i32 %v
}

define i32 @initial_exec() {
; The two selectors schedule the second gottprel chunk differently relative to
; the GOT base computation, so these are order-independent.
; CHECK-LABEL: initial_exec:
; CHECK-DAG:     movz {{x[0-9]+}}, #:gottprel_g1:ie
; CHECK-DAG:     movk {{x[0-9]+}}, #:gottprel_g0_nc:ie
; CHECK-DAG:     adr {{x[0-9]+}}, {{.Ltmp[0-9]+}}
; CHECK-DAG:     movz x17, #:prel_g3:_GLOBAL_OFFSET_TABLE_+4
; CHECK-DAG:     movk x17, #:prel_g0_nc:_GLOBAL_OFFSET_TABLE_+16
; The GOT is indexed by a register, not a fixed offset, and the thread pointer
; is added to what comes back.
; CHECK:         ldr {{x[0-9]+}}, [{{x[0-9]+}}, {{x[0-9]+}}]
; CHECK:         mrs {{x[0-9]+}}, TPIDR_EL0
; No ADRP anywhere: that reach limit is what this code model exists to escape.
; CHECK-NOT:     {{[ \t]adrp[ \t]}}
  %v = load i32, ptr @ie
  ret i32 %v
}

@gd = external thread_local global i32
@gd2 = external thread_local global i32
@ld = internal thread_local global i32 0

define i32 @general_dynamic() {
; CHECK-LABEL: general_dynamic:
; CHECK:         adr [[GOT:x[0-9]+]], {{.Ltmp[0-9]+}}
; CHECK:         movz x17, #:prel_g3:_GLOBAL_OFFSET_TABLE_+4
; CHECK:         add [[GOT]], [[GOT]], x17
; CHECK-NEXT:    movz x0, #:tlsdesc_off_g1:gd
; CHECK-NEXT:    movk x0, #:tlsdesc_off_g0_nc:gd
; CHECK-NEXT:    .tlsdescldr gd
; CHECK-NEXT:    ldr x1, [[[GOT]], x0]
; CHECK-NEXT:    .tlsdescadd gd
; CHECK-NEXT:    add x0, [[GOT]], x0
; CHECK-NEXT:    .tlsdesccall gd
; CHECK-NEXT:    blr x1
; CHECK:         mrs {{x[0-9]+}}, TPIDR_EL0
; CHECK-NOT:     {{[ \t]adrp[ \t]}}
  %v = load i32, ptr @gd
  ret i32 %v
}

define i32 @local_dynamic() {
; CHECK-LABEL: local_dynamic:
; CHECK:         movz x0, #:tlsdesc_off_g1:ld
; CHECK-NEXT:    movk x0, #:tlsdesc_off_g0_nc:ld
; CHECK-NEXT:    .tlsdescldr ld
; CHECK-NEXT:    ldr x1, [[[GOT:x[0-9]+]], x0]
; CHECK-NEXT:    .tlsdescadd ld
; CHECK-NEXT:    add x0, [[GOT]], x0
; CHECK-NEXT:    .tlsdesccall ld
; CHECK-NEXT:    blr x1
; CHECK-NOT:     {{[ \t]adrp[ \t]}}
  %v = load i32, ptr @ld
  ret i32 %v
}

define i32 @two_accesses() {
; The GOT base is computed once and is live across the first descriptor call,
; which preserves every register but x0, x1, x16 and the link register.
; CHECK-LABEL: two_accesses:
; CHECK:         adr [[GOT:x[0-9]+]], {{.Ltmp[0-9]+}}
; CHECK-NOT:     adr
; CHECK:         movz x0, #:tlsdesc_off_g1:gd
; CHECK:         ldr x1, [[[GOT]], x0]
; CHECK:         blr x1
; CHECK-NOT:     adr
; CHECK:         movz x0, #:tlsdesc_off_g1:gd2
; CHECK:         ldr x1, [[[GOT]], x0]
; CHECK:         blr x1
; CHECK-NOT:     adr
; CHECK:         ret
  %a = load i32, ptr @gd
  %b = load i32, ptr @gd2
  %c = add i32 %a, %b
  ret i32 %c
}

@ld2 = internal thread_local global i32 0

define i32 @two_local_dynamic() {
; With local-dynamic code generation enabled, the module's TLS base comes from
; one descriptor call against _TLS_MODULE_BASE_, shared by both accesses, and
; each variable is a DTPREL offset from it.
; LD-LABEL: two_local_dynamic:
; LD:            movz x0, #:tlsdesc_off_g1:_TLS_MODULE_BASE_
; LD-NEXT:       movk x0, #:tlsdesc_off_g0_nc:_TLS_MODULE_BASE_
; LD-NEXT:       .tlsdescldr _TLS_MODULE_BASE_
; LD-NEXT:       ldr x1, [{{x[0-9]+}}, x0]
; LD-NEXT:       .tlsdescadd _TLS_MODULE_BASE_
; LD-NEXT:       add x0, {{x[0-9]+}}, x0
; LD-NEXT:       .tlsdesccall _TLS_MODULE_BASE_
; LD-NEXT:       blr x1
; LD-NOT:        tlsdesc
; LD-DAG:        :dtprel_hi12:ld
; LD-DAG:        :dtprel_hi12:ld2
; LD:            ret
  %a = load i32, ptr @ld
  %b = load i32, ptr @ld2
  %c = add i32 %a, %b
  ret i32 %c
}
