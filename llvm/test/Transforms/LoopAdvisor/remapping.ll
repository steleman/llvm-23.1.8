; The report of the loop advisor on arrays of records: the tests of the
; array remapping pass, which the advisor asks without changing anything.
;
; RUN: opt -passes=loop-advisor -S %S/../ArrayRemapping/records.ll 2>&1 \
; RUN:   | FileCheck %s
; RUN: opt -passes=loop-advisor -loop-advisor-all -disable-output \
; RUN:   %S/../ArrayRemapping/unchanged.ll 2>&1 | FileCheck %s --check-prefix=NO

; CHECK: Array remapping: worth trying
; CHECK: records of {{[0-9]+}} elements of 8 bytes. Every use is understood.
; CHECK: Option: -farray-remapping.
; The module is as it was.
; CHECK: call {{.*}}@malloc
; CHECK-NOT: remapped

; NO: Array remapping: does not apply
; NO-NEXT: cannot be remapped:
