import os
from flask import Flask, render_template, request, jsonify, send_file
from ml_engine import (
    init_db_from_csv,
    run_full_ml_pipeline,
    add_student_record,
    delete_student_record,
    predict_single_student,
    EXPORT_CSV,
    EXPORT_XLSX,
)

app = Flask(__name__)


@app.route("/")
def index():
    init_db_from_csv()
    return render_template("index.html")


@app.route("/api/pipeline", methods=["GET"])
def api_pipeline():
    results = run_full_ml_pipeline()
    return jsonify(results)


@app.route("/api/students", methods=["POST"])
def api_add_student():
    data = request.get_json(force=True)
    add_student_record(data)
    return jsonify({"status": "ok", "message": f"Added student {data.get('student_id')}"})


@app.route("/api/students/<student_id>", methods=["DELETE"])
def api_delete_student(student_id):
    delete_student_record(student_id)
    return jsonify({"status": "ok", "message": f"Deleted student {student_id}"})


@app.route("/api/reset", methods=["POST"])
def api_reset_dataset():
    init_db_from_csv(force_reset=True)
    return jsonify({"status": "ok", "message": "Restored original 500 records from student_performance.csv"})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    prediction = predict_single_student(data)
    return jsonify(prediction)


@app.route("/download/csv")
def download_csv():
    run_full_ml_pipeline()
    return send_file(EXPORT_CSV, as_attachment=True, download_name="processed_student_performance.csv")


@app.route("/download/xlsx")
def download_xlsx():
    run_full_ml_pipeline()
    return send_file(EXPORT_XLSX, as_attachment=True, download_name="processed_student_performance.xlsx")


if __name__ == "__main__":
    init_db_from_csv()
    print("=" * 68)
    print("  MC6106 MINI STUDENT MANAGER & ML LAB PORTAL")
    print("  Running at: http://127.0.0.1:5000")
    print("=" * 68)
    app.run(host="127.0.0.1", port=5000, debug=False)
