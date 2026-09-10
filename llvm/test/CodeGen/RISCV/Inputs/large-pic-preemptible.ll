; Input for large-codemodel-pic-prototype.ll -- a preemptible symbol, which the
; prototype does not handle yet: its distance is not a link-time constant, so
; it needs a writable indirection slot.
@preemptible = external global i32

define i32 @f() {
  %v = load i32, ptr @preemptible
  ret i32 %v
}
