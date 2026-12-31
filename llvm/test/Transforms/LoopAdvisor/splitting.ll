; The report of the loop advisor on loops with a test that goes one way for
; good once it has gone that way: the loops of the loop splitting test.
;
; RUN: opt -passes=loop-advisor -disable-output \
; RUN:   %S/../LoopSplit/basic.ll 2>&1 | FileCheck %s
; The loop whose test keeps changing and the one whose test is on memory are
; not among them: two entries.
; RUN: opt -passes=loop-advisor -disable-output \
; RUN:   %S/../LoopSplit/basic.ll 2>&1 | FileCheck %s --check-prefix=TWO

; CHECK: Loop splitting: worth trying
; CHECK-NEXT: The loop has a test that, once it is false, stays false
; CHECK: Option: -fsplit-loops.
; CHECK-NEXT: In the source, for this loop only: "#pragma loopopt split".
; CHECK-NEXT: loop: stays_false,

; CHECK: Loop splitting: worth trying
; CHECK: loop: stays_true,

; TWO-COUNT-2: Loop splitting:
; TWO-NOT: Loop splitting:
