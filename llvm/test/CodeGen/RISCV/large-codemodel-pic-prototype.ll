; RUN: llc -mtriple=riscv64 -code-model=large -relocation-model=pic \
; RUN:   -riscv-large-pic -o - %s | FileCheck %s
; RUN: not llc -mtriple=riscv64 -code-model=large -relocation-model=pic \
; RUN:   -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=OFF
; RUN: not llc -mtriple=riscv64 -code-model=large -relocation-model=pic \
; RUN:   -riscv-large-pic -o /dev/null %S/Inputs/large-pic-preemptible.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PREEMPTIBLE

; Prototype of the position-independent large code model proposed against
; riscv-elf-psabi-doc#388. Not a ratified ABI, hence the opt-in flag.
;
; The pool entry holds the displacement from itself to the symbol rather than
; the symbol's address. That is a link-time constant, emitted as an ADD64/SUB64
; pair, so the pool needs no dynamic relocation and can stay in a read-only
; section within auipc range of the code. Today's absolute pool cannot: linking
; it into a shared object fails with "relocation R_RISCV_64 cannot be used
; against symbol".

; OFF: LLVM ERROR: the large code model is not supported with position-independent code
; PREEMPTIBLE: LLVM ERROR: prototype large PIC: preemptible symbols are not implemented yet

@local = internal global i32 7

define i32 @load_local() {
; The entry is labelled so the difference can be taken against its own address.
; CHECK-LABEL: .LCPI0_0:
; CHECK-NEXT:  [[ENTRY:.Ltmp[0-9]+]]:
; CHECK-NEXT:    .quad local-[[ENTRY]]
;
; CHECK-LABEL: load_local:
; CHECK:         auipc [[REG:a[0-9]+]], %pcrel_hi(.LCPI0_0)
; CHECK-NEXT:    addi [[REG]], [[REG]], %pcrel_lo({{.*}})
; CHECK-NEXT:    ld [[DISP:a[0-9]+]], 0([[REG]])
; CHECK-NEXT:    add [[REG]], [[REG]], [[DISP]]
; CHECK-NEXT:    lw a0, 0([[REG]])
  %v = load i32, ptr @local
  ret i32 %v
}
