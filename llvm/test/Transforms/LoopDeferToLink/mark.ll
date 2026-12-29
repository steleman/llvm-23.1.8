; The loops that may be fused at link time are marked when a file is
; compiled, and with -defer-candidate-loops-to-link the loop vectorizer and
; the unroller leave them alone: the loop of a routine, and loops of one
; function that store to the same memory in the same steps. Other loops are
; vectorized as always.
;
; RUN: opt -passes=loop-defer-to-link -S %s | FileCheck %s --check-prefix=MARK
; RUN: opt -passes='loop-defer-to-link,loop-vectorize' -mcpu=haswell \
; RUN:   -force-vector-width=2 -defer-candidate-loops-to-link -S %s \
; RUN:   | FileCheck %s --check-prefix=SKIP
; At link time the option is not given, and the mark means nothing.
; RUN: opt -passes='loop-defer-to-link,loop-vectorize' -mcpu=haswell \
; RUN:   -force-vector-width=2 -S %s | FileCheck %s --check-prefix=LINK
; The unroller.
; RUN: opt -passes='loop-defer-to-link,loop-unroll' -unroll-runtime \
; RUN:   -unroll-count=2 -defer-candidate-loops-to-link -S %s \
; RUN:   | FileCheck %s --check-prefix=NOUNROLL
; RUN: opt -passes='loop-defer-to-link,loop-unroll' -unroll-runtime \
; RUN:   -unroll-count=2 -S %s | FileCheck %s --check-prefix=UNROLL

; MARK-LABEL: define {{.*}}@routine(
; MARK: br i1 {{.*}}, !llvm.loop [[ROUTINE:![0-9]+]]
; MARK-LABEL: define {{.*}}@row(
; MARK: br i1 {{.*}}, !llvm.loop [[ROW1:![0-9]+]]
; MARK: br i1 {{.*}}, !llvm.loop [[ROW2:![0-9]+]]
; MARK-LABEL: define {{.*}}@apart(
; MARK-NOT: !llvm.loop
; MARK-LABEL: define {{.*}}@calls(
; MARK-NOT: !llvm.loop
; MARK: [[ROUTINE]] = distinct !{[[ROUTINE]], [[DEFER:![0-9]+]]}
; MARK: [[DEFER]] = !{!"llvm.loop.defer_to_link", i32 1}
; MARK: [[ROW1]] = distinct !{[[ROW1]], [[DEFER]]}
; MARK: [[ROW2]] = distinct !{[[ROW2]], [[DEFER]]}

; SKIP-LABEL: define {{.*}}@routine(
; SKIP-NOT: vector.body{{[0-9]*}}:
; SKIP-LABEL: define {{.*}}@row(
; The third loop of the function is not of the row.
; SKIP: vector.body{{[0-9]*}}:
; SKIP: fmul <2 x double>
; SKIP-NOT: vector.body{{[0-9]*}}:
; SKIP-LABEL: define {{.*}}@apart(
; SKIP: vector.body{{[0-9]*}}:
; SKIP: vector.body{{[0-9]*}}:
; SKIP-LABEL: define {{.*}}@calls(

; LINK-LABEL: define {{.*}}@routine(
; LINK: vector.body{{[0-9]*}}:
; LINK-LABEL: define {{.*}}@row(
; LINK: vector.body{{[0-9]*}}:
; LINK: vector.body{{[0-9]*}}:
; LINK: vector.body{{[0-9]*}}:
; LINK-LABEL: define {{.*}}@apart(

; NOUNROLL-LABEL: define {{.*}}@routine(
; NOUNROLL-NOT: for.body.epil:
; NOUNROLL-LABEL: define {{.*}}@row(
; NOUNROLL-NOT: for.body.epil:
; NOUNROLL: for.body16.epil:
; NOUNROLL-LABEL: define {{.*}}@apart(
; NOUNROLL: for.body.epil:

; UNROLL-LABEL: define {{.*}}@routine(
; UNROLL: for.body.epil:
; UNROLL-LABEL: define {{.*}}@row(
; UNROLL: for.body.epil:

target triple = "x86_64-unknown-linux-gnu"

; Function Attrs: nounwind uwtable
define dso_local void @routine(ptr noundef %p, i64 noundef %n, i64 noundef %mask, i64 noundef %bit) {
entry:
  %cmp5 = icmp sgt i64 %n, 0
  br i1 %cmp5, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.inc
  %i.06 = phi i64 [ %inc, %for.inc ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.06
  %state = getelementptr inbounds nuw i8, ptr %arrayidx, i64 8
  %0 = load i64, ptr %state, align 8
  %and = and i64 %0, %mask
  %tobool.not = icmp eq i64 %and, 0
  br i1 %tobool.not, label %for.inc, label %if.then

if.then:                                          ; preds = %for.body
  %arrayidx1 = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.06
  %state2 = getelementptr inbounds nuw i8, ptr %arrayidx1, i64 8
  %1 = load i64, ptr %state2, align 8
  %xor = xor i64 %1, %bit
  store i64 %xor, ptr %state2, align 8
  br label %for.inc

for.inc:                                          ; preds = %for.body, %if.then
  %inc = add nuw nsw i64 %i.06, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.end

for.end:                                          ; preds = %for.inc, %entry
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(ptr captures(none))

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(ptr captures(none))

; Function Attrs: nounwind uwtable
define dso_local void @row(ptr noundef %p, i64 noundef %n, i64 noundef %a, i64 noundef %b, ptr noundef %out) {
entry:
  %cmp12 = icmp sgt i64 %n, 0
  br i1 %cmp12, label %for.body, label %for.cond2.preheader

for.cond2.preheader:                              ; preds = %for.body, %entry
  %cmp314 = icmp sgt i64 %n, 0
  br i1 %cmp314, label %for.body5, label %for.cond13.preheader

for.body:                                         ; preds = %entry, %for.body
  %i.013 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.013
  %state = getelementptr inbounds nuw i8, ptr %arrayidx, i64 8
  %0 = load i64, ptr %state, align 8
  %xor = xor i64 %0, %a
  store i64 %xor, ptr %state, align 8
  %inc = add nuw nsw i64 %i.013, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond2.preheader

for.cond13.preheader:                             ; preds = %for.body5, %for.cond2.preheader
  %cmp1416 = icmp sgt i64 %n, 0
  br i1 %cmp1416, label %for.body16, label %for.end21

for.body5:                                        ; preds = %for.cond2.preheader, %for.body5
  %i1.015 = phi i64 [ %inc10, %for.body5 ], [ 0, %for.cond2.preheader ]
  %arrayidx6 = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i1.015
  %state7 = getelementptr inbounds nuw i8, ptr %arrayidx6, i64 8
  %1 = load i64, ptr %state7, align 8
  %xor8 = xor i64 %1, %b
  store i64 %xor8, ptr %state7, align 8
  %inc10 = add nuw nsw i64 %i1.015, 1
  %cmp3 = icmp slt i64 %inc10, %n
  br i1 %cmp3, label %for.body5, label %for.cond13.preheader

for.body16:                                       ; preds = %for.cond13.preheader, %for.body16
  %i12.017 = phi i64 [ %inc20, %for.body16 ], [ 0, %for.cond13.preheader ]
  %arrayidx17 = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i12.017
  %2 = load double, ptr %arrayidx17, align 8
  %mul = fmul double %2, 2.000000e+00
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i12.017
  store double %mul, ptr %arrayidx18, align 8
  %inc20 = add nuw nsw i64 %i12.017, 1
  %cmp14 = icmp slt i64 %inc20, %n
  br i1 %cmp14, label %for.body16, label %for.end21

for.end21:                                        ; preds = %for.body16, %for.cond13.preheader
  ret void
}

; Function Attrs: nounwind uwtable
define dso_local void @apart(ptr noundef %x, ptr noundef %y, i64 noundef %n) {
entry:
  %cmp10 = icmp sgt i64 %n, 0
  br i1 %cmp10, label %for.body, label %for.cond3.preheader

for.cond3.preheader:                              ; preds = %for.body, %entry
  %cmp412 = icmp sgt i64 %n, 0
  br i1 %cmp412, label %for.body6, label %for.end11

for.body:                                         ; preds = %entry, %for.body
  %i.011 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %i.011
  %0 = load double, ptr %arrayidx, align 8
  %add = fadd double %0, 1.000000e+00
  %arrayidx1 = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %i.011
  store double %add, ptr %arrayidx1, align 8
  %inc = add nuw nsw i64 %i.011, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.cond3.preheader

for.body6:                                        ; preds = %for.cond3.preheader, %for.body6
  %i2.013 = phi i64 [ %inc10, %for.body6 ], [ 0, %for.cond3.preheader ]
  %arrayidx7 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %i2.013
  %1 = load double, ptr %arrayidx7, align 8
  %mul = fmul double %1, 3.000000e+00
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %i2.013
  store double %mul, ptr %arrayidx8, align 8
  %inc10 = add nuw nsw i64 %i2.013, 1
  %cmp4 = icmp slt i64 %inc10, %n
  br i1 %cmp4, label %for.body6, label %for.end11

for.end11:                                        ; preds = %for.body6, %for.cond3.preheader
  ret void
}

; Function Attrs: nounwind uwtable
define dso_local void @calls(ptr noundef %p, i64 noundef %n) {
entry:
  %cmp4 = icmp sgt i64 %n, 0
  br i1 %cmp4, label %for.body, label %for.end

for.body:                                         ; preds = %entry, %for.body
  %i.05 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i.05
  %state = getelementptr inbounds nuw i8, ptr %arrayidx, i64 8
  %0 = load i64, ptr %state, align 8
  %xor = xor i64 %0, 1
  store i64 %xor, ptr %state, align 8
  call void @note(i64 noundef %i.05)
  %inc = add nuw nsw i64 %i.05, 1
  %cmp = icmp slt i64 %inc, %n
  br i1 %cmp, label %for.body, label %for.end

for.end:                                          ; preds = %for.body, %entry
  ret void
}

declare void @note(i64 noundef)



