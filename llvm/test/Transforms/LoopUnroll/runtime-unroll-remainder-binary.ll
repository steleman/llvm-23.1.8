; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-remainder -unroll-remainder-binary | FileCheck %s --check-prefixes=CHECK,BINARY
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-remainder | FileCheck %s --check-prefixes=CHECK,LINEAR
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-remainder -unroll-remainder-table | FileCheck %s --check-prefixes=CHECK,TABLE
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-remainder -unroll-remainder-binary -unroll-runtime-epilog=false | FileCheck %s --check-prefix=PROLOG

; With -unroll-remainder-binary the remainder of a loop that is unrolled at
; run time by a power of two is split by the bits of its trip count: 4, 2
; and 1 iterations in a row, each behind one test, with no loop.  Without
; it the remainder is 7 iterations with a test after each.  Either way
; there are 8 + 7 copies of the body.
;
; With -unroll-remainder-table the seven iterations are in a row that is
; entered through a switch at the one from which as many are left as the
; remainder has, and has no test in it.  The counter of the loop is not
; carried from copy to copy: it is a constant away from where it ends.

define i64 @hash(ptr %p, i64 %n, i64 %h) {
; CHECK-LABEL: define i64 @hash(
; CHECK:         %xtraiter = and i64 %n, 7
;
; The loop itself, eight iterations at a time.
; CHECK:       for.body:
; CHECK:         %mul.7 = mul i64
; CHECK:         br i1 %{{.*}}, label %{{.*}}, label %for.body
;
; Four iterations if the remainder has at least four, with no test between
; them, then a test for whether anything is left.
; BINARY:        %[[R4:.*]] = and i64 %xtraiter, 3
; BINARY:      for.body.epil:
; BINARY-NOT:    br i1
; BINARY:        %mul.epil.3 = mul i64
; BINARY:        icmp ne i64 %[[R4]], 0
;
; Two if what is left has at least two, then one.
; BINARY:        %[[R2:.*]] = and i64 %[[R4]], 1
; BINARY:      for.body.epil.epil:
; BINARY-NOT:    br i1
; BINARY:        %mul.epil.epil.1 = mul i64
; BINARY:        icmp ne i64 %[[R2]], 0
; BINARY:        %mul.epil.epil.epil = mul i64
; BINARY-NOT:    mul i64
;
; Seven iterations with a test after each.
; LINEAR:      for.body.epil:
; LINEAR:        %mul.epil = mul i64
; LINEAR:        br i1
; LINEAR:      for.body.epil.1:
; LINEAR:        br i1
; LINEAR:      for.body.epil.6:
; LINEAR:        %mul.epil.6 = mul i64
; LINEAR-NOT:    mul i64
;
; TABLE:         %i.epil.end = add i64 %i.epil.init, %{{.*}}
; TABLE:         switch i64 %xtraiter, label %for.body.epil.tbl0 [
; TABLE-NEXT:      i64 6, label %for.body.epil.tbl1
; TABLE:           i64 1, label %for.body.epil
; TABLE-NEXT:    ]
; TABLE:       for.body.epil.tbl0:
; TABLE-NEXT:    %acc.epil.tbl0 = phi i64 [ %acc.epil.init, %for.body.epil.preheader ]
; TABLE:         %i.epil.tbl0 = sub i64 %i.epil.end, 7
; TABLE:         br label %for.body.epil.tbl1
; TABLE:       for.body.epil.tbl1:
; TABLE-NEXT:    %acc.epil.tbl1 = phi i64 [ %acc.epil.init, %for.body.epil.preheader ], [ %mul.epil.tbl0, %for.body.epil.tbl0 ]
; TABLE:         %i.epil.tbl1 = sub i64 %i.epil.end, 6
; TABLE:       for.body.epil:
; TABLE:         %i.epil = sub i64 %i.epil.end, 1
; TABLE:         %mul.epil = mul i64
; TABLE-NOT:     br i1
;
; The same in front of the loop: fifteen copies of the body.
; PROLOG-LABEL: define i64 @hash(
; PROLOG-COUNT-15: mul i64
; PROLOG-NOT:    mul i64
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inc, %n
  br i1 %c, label %exit, label %for.body

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}
