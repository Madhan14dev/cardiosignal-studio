#!/bin/bash
# ECG Dataset Inspection - Quick Start Guide
# =============================================

set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset_dir="$script_dir/../dataset"

echo "======================================================================"
echo "ECG Dataset Inspection Suite - Quick Start"
echo "======================================================================"
echo ""
echo "This script will run a comprehensive inspection of your QTDB/LUDB"
echo "datasets to identify where data is being lost in the pipeline."
echo ""

# Run Phase 0: Check dataset availability
echo "--------------------------------------------"
echo "Phase 0: Checking Dataset Availability"
echo "--------------------------------------------"
echo ""

QTDB_COUNT=$(find "$dataset_dir/qtdb" -name "*.hea" 2>/dev/null | wc -l)
LUDB_COUNT=$(find "$dataset_dir/ludb" -name "*.hea" 2>/dev/null | wc -l)

echo "Found QTDB records: $QTDB_COUNT"
echo "Found LUDB records: $LUDB_COUNT"
echo ""

if [ "$LUDB_COUNT" -eq 0 ]; then
    echo "⚠️  WARNING: No LUDB records found! Check path:"
    echo "    $dataset_dir/ludb"
    exit 1
fi

# Run Phase 1: Full Inspection
echo "--------------------------------------------"
echo "Phase 1: Running Full Inspection"
echo "--------------------------------------------"
echo ""
echo "This will analyze:"
echo "  1. Raw annotation loading (QTDB & LUDB)"
echo "  2. Label mapping differences (V1 vs V2)"
echo "  3. Window creation and validation patterns"
echo "  4. Complete data flow trace on sample records"
echo ""
echo "Starting inspection... (this may take 2-5 minutes)"
echo ""

python3 "$script_dir/ecg_dataset_inspector.py" 2>&1 | tee "$script_dir/inspection_output.txt"

# Run Phase 2: Generate Report Template
echo ""
echo "--------------------------------------------"
echo "Phase 2: Creating Report Template"
echo "--------------------------------------------"
echo ""

python3 "$script_dir/create_inspection_report.py"

echo ""
echo "======================================================================"
echo "INSPECTION COMPLETE"
echo "======================================================================"
echo ""
echo "Output files:"
echo "  1. Full inspection output:"
echo "     → $script_dir/inspection_output.txt"
echo ""
echo "  2. Report template (fill this in):"
echo "     → $script_dir/ECG_INSPECTION_REPORT_TEMPLATE.md"
echo ""
echo "Next steps:"
echo "  1. Review inspection_output.txt"
echo "  2. Extract key numbers into the report template"
echo "  3. Answer the diagnostic questions"
echo "  4. Identify root causes of data loss"
echo "  5. Decide on fixes (V1 mapping, validation rules, etc.)"
echo ""
echo "======================================================================"
echo ""
