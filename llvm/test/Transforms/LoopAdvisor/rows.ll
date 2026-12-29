; The report of the loop advisor on loops that walk and change the same
; memory one after another: worth fusing if the memory is larger than the
; second-level cache, not if it fits in the first, and not to be told if the
; number of iterations is not known.
;
; RUN: opt -passes=loop-advisor -disable-output %s 2>&1 | FileCheck %s
; RUN: opt -passes=loop-advisor -loop-advisor-all -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ALL
; RUN: opt -passes=loop-advisor -loop-advisor-output=%t -disable-output %s \
; RUN:   2>&1 | count 0
; RUN: FileCheck %s < %t

; CHECK: Loop advisor: 6 innermost loops
; CHECK: Profile: none

; CHECK: Loop fusion: cannot tell
; CHECK-NEXT: 2 loops in unknown walk and change the same memory in the same steps.
; CHECK-NEXT: how much data the loops walk is not known; a profile would say.
; CHECK-NEXT: Option: -flto-loop-fusion
; CHECK: iterations: known only when it runs
; CHECK-NEXT: walks memory in steps of 16 bytes, uses 8 of each, stores

; CHECK: Loop fusion: worth trying
; CHECK-NEXT: 2 loops in large walk and change the same memory in the same steps.
; CHECK-NEXT: the loops walk 7.6 MB, more than the second-level cache
; CHECK: iterations: 1000000
; CHECK-NEXT: walks memory in steps of 8 bytes, uses 8 of each, stores

; CHECK-NOT: little

; CHECK: Unconditional stores: cannot tell
; CHECK-NEXT: 2 loops store under a condition to memory that every iteration loads

; ALL: Loop fusion: not worth trying
; ALL-NEXT: 2 loops in little walk and change the same memory in the same steps.
; ALL-NEXT: the loops walk 8000 bytes, which fits in the first-level cache

target triple = "x86_64-unknown-linux-gnu"
target triple = "x86_64-unknown-linux-gnu"

@big = internal global [1000000 x double] zeroinitializer, align 16
@small = internal global [1000 x double] zeroinitializer, align 16

; Function Attrs: nounwind uwtable
define dso_local void @unknown(ptr noundef %p, i64 noundef %n, i64 noundef %a, i64 noundef %b) {
entry:
  %cmp13 = icmp sgt i64 %n, 0
  br i1 %cmp13, label %for.body, label %for.cond4.preheader

for.cond4.preheader:                              ; preds = %for.inc, %entry
  %cmp515 = icmp sgt i64 %n, 0
  br i1 %cmp515, label %for.body7, label %for.end19

for.body:                                         ; preds = %entry, %for.inc
  %i.014 = phi i64 [ %inc, %for.inc ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.014
  %mask = getelementptr inbounds nuw i8, ptr %arrayidx, i64 8
  %0 = load i64, ptr %mask, align 8
  %and = and i64 %0, %a
  %tobool.not = icmp eq i64 %and, 0
  br i1 %tobool.not, label %for.inc, label %if.then

if.then:                                          ; preds = %for.body
  %arrayidx1 = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.014
  %mask2 = getelementptr inbounds nuw i8, ptr %arrayidx1, i64 8
  %1 = load i64, ptr %mask2, align 8
  %xor = xor i64 %1, %b
  store i64 %xor, ptr %mask2, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i64 %i.014, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond4.preheader

for.body7:                                        ; preds = %for.cond4.preheader, %for.inc17
  %i3.016 = phi i64 [ %inc18, %for.inc17 ], [ 0, %for.cond4.preheader ]
  %arrayidx8 = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i3.016
  %mask9 = getelementptr inbounds nuw i8, ptr %arrayidx8, i64 8
  %2 = load i64, ptr %mask9, align 8
  %and10 = and i64 %2, %b
  %tobool11.not = icmp eq i64 %and10, 0
  br i1 %tobool11.not, label %for.inc17, label %if.then12

if.then12:                                        ; preds = %for.body7
  %arrayidx13 = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i3.016
  %mask14 = getelementptr inbounds nuw i8, ptr %arrayidx13, i64 8
  %3 = load i64, ptr %mask14, align 8
  %xor15 = xor i64 %3, %a
  store i64 %xor15, ptr %mask14, align 8
  br label %for.inc17

for.inc17:                                        ; preds = %for.body7, %if.then12
  %inc18 = add nuw nsw i64 %i3.016, 1
  %cmp5 = icmp slt i64 %inc18, %n
  br i1 %cmp5, label %for.body7, label %for.end19

for.end19:                                        ; preds = %for.inc17, %for.cond4.preheader
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none))

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none))

; Function Attrs: nounwind uwtable
define dso_local void @large() {
entry:
  br label %for.body

for.body:                                         ; preds = %entry, %for.body
  %i.05 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %idxprom = zext nneg i32 %i.05 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @big, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %add = fadd double %0, 1.000000e+00
  store double %add, ptr %arrayidx, align 8
  %inc = add nuw nsw i32 %i.05, 1
  %cmp = icmp samesign ult i32 %i.05, 999999
  br i1 %cmp, label %for.body, label %for.body5

for.body5:                                        ; preds = %for.body, %for.body5
  %i1.06 = phi i32 [ %inc9, %for.body5 ], [ 0, %for.body ]
  %idxprom6 = zext nneg i32 %i1.06 to i64
  %arrayidx7 = getelementptr inbounds nuw [8 x i8], ptr @big, i64 %idxprom6
  %1 = load double, ptr %arrayidx7, align 8
  %mul = fmul double %1, 3.000000e+00
  store double %mul, ptr %arrayidx7, align 8
  %inc9 = add nuw nsw i32 %i1.06, 1
  %cmp3 = icmp samesign ult i32 %i1.06, 999999
  br i1 %cmp3, label %for.body5, label %for.end10

for.end10:                                        ; preds = %for.body5
  ret void
}

; Function Attrs: nounwind uwtable
define dso_local void @little() {
entry:
  br label %for.body

for.body:                                         ; preds = %entry, %for.body
  %i.05 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %idxprom = zext nneg i32 %i.05 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @small, i64 %idxprom
  %0 = load double, ptr %arrayidx, align 8
  %add = fadd double %0, 1.000000e+00
  store double %add, ptr %arrayidx, align 8
  %inc = add nuw nsw i32 %i.05, 1
  %cmp = icmp samesign ult i32 %i.05, 999
  br i1 %cmp, label %for.body, label %for.body5

for.body5:                                        ; preds = %for.body, %for.body5
  %i1.06 = phi i32 [ %inc9, %for.body5 ], [ 0, %for.body ]
  %idxprom6 = zext nneg i32 %i1.06 to i64
  %arrayidx7 = getelementptr inbounds nuw [8 x i8], ptr @small, i64 %idxprom6
  %1 = load double, ptr %arrayidx7, align 8
  %mul = fmul double %1, 3.000000e+00
  store double %mul, ptr %arrayidx7, align 8
  %inc9 = add nuw nsw i32 %i1.06, 1
  %cmp3 = icmp samesign ult i32 %i1.06, 999
  br i1 %cmp3, label %for.body5, label %for.end10

for.end10:                                        ; preds = %for.body5
  ret void
}



