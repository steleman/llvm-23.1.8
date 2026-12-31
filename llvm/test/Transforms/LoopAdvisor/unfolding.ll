; The report of the loop advisor on loops whose variables are irregular in
; the first iterations only: the loops of the loop unfolding test.
;
; RUN: opt -passes=loop-advisor -disable-output \
; RUN:   %S/../LoopUnroll/loop-unfolding.ll 2>&1 | FileCheck %s

; CHECK: Loop unfolding: worth trying
; CHECK-NEXT: After 2 iterations the variables that the loop carries are invariant or linear in its counter.
; CHECK-NEXT: Without the option 1 iteration is peeled
; CHECK: Option: -floop-unfolding.
; CHECK-NEXT: In the source, for this loop only: "#pragma loopopt unfold".
; CHECK-NEXT: loop: idx,

; CHECK: Loop unfolding: worth trying
; CHECK-NEXT: After 3 iterations
; CHECK-NEXT: Without the option 2 iterations are peeled
; CHECK: loop: conditional,

; CHECK-NOT: changing
