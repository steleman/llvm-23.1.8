; RUN: llc -mtriple=riscv64 -code-model=large -relocation-model=pic \
; RUN:   -riscv-large-pic -o - %s | FileCheck %s
; RUN: not llc -mtriple=riscv64 -code-model=large -relocation-model=pic \
; RUN:   -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=OFF

; Prototype of the position-independent large code model proposed against
; riscv-elf-psabi-doc#388. Not a ratified ABI, hence the opt-in flag.
;
; A pool entry holds a displacement from its own address rather than an
; address, which is a link-time constant and so needs no dynamic relocation:
; the pool stays read-only and within auipc range of the code. Today's absolute
; pool cannot be linked into a shared object at all, failing with "relocation
; R_RISCV_64 cannot be used against symbol".
;
; A non-preemptible symbol's displacement points at the symbol. A preemptible
; one's distance is not known until load time, so the displacement points at a
; writable slot in .data.rel.ro which holds the address and takes the dynamic
; relocation, exactly as a GOT entry does.

; OFF: LLVM ERROR: the large code model is not supported with position-independent code

@preemptible = external global i32
@local = internal global i32 7

define i32 @load_local() {
; CHECK-LABEL: .LCPI0_0:
; CHECK-NEXT:  [[E0:.Ltmp[0-9]+]]:
; CHECK-NEXT:    .quad local-[[E0]]
;
; CHECK-LABEL: load_local:
; CHECK:         auipc [[R:a[0-9]+]], %pcrel_hi(.LCPI0_0)
; CHECK-NEXT:    addi [[R]], [[R]], %pcrel_lo({{.*}})
; CHECK-NEXT:    ld [[D:a[0-9]+]], 0([[R]])
; CHECK-NEXT:    add [[R]], [[R]], [[D]]
; CHECK-NEXT:    lw a0, 0([[R]])
  %v = load i32, ptr @local
  ret i32 %v
}

define i32 @load_preemptible() {
; The displacement names the slot, and one extra load dereferences it.
; CHECK-LABEL: .LCPI1_0:
; CHECK-NEXT:  [[E1:.Ltmp[0-9]+]]:
; CHECK-NEXT:    .quad .Lrvlp.preemptible-[[E1]]
;
; CHECK-LABEL: load_preemptible:
; CHECK:         auipc [[R:a[0-9]+]], %pcrel_hi(.LCPI1_0)
; CHECK-NEXT:    addi [[R]], [[R]], %pcrel_lo({{.*}})
; CHECK-NEXT:    ld [[D:a[0-9]+]], 0([[R]])
; CHECK-NEXT:    add [[R]], [[R]], [[D]]
; CHECK-NEXT:    ld [[R]], 0([[R]])
; CHECK-NEXT:    lw a0, 0([[R]])
  %v = load i32, ptr @preemptible
  ret i32 %v
}

; The slot table is writable, so it goes in .data.rel.ro rather than beside the
; code. Only preemptible targets get a slot.
; CHECK:         .section .data.rel.ro
; CHECK:       .Lrvlp.preemptible:
; CHECK-NEXT:    .quad preemptible
; CHECK-NOT:   .Lrvlp.local
