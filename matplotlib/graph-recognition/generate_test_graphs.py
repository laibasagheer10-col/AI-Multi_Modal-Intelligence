import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Import custom modules
from preprocessing import ImagePreprocessor
from detector import GraphDetector
from ocr_engine import OCREngine
from rule_engine import RuleEngine
from value_extractor import ValueExtractor
from summary import SummaryGenerator
import utils

def create_sample_graphs(output_dir: str = 'images'):
    """
    Generates sample graph images using matplotlib for validation.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Generate Bar Chart
    plt.figure(figsize=(8, 6))
    categories = ['Apples', 'Bananas', 'Oranges', 'Grapes', 'Pears']
    values = [45, 30, 55, 15, 40]
    plt.bar(categories, values, color='#667eea', width=0.6)
    plt.title('Fruit Distribution Q1', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Fruit Categories', fontsize=12)
    plt.ylabel('Quantity Sold', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    bar_path = os.path.join(output_dir, 'bar_chart.png')
    plt.savefig(bar_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Bar Chart at: {bar_path}")

    # 2. Generate Line Chart
    plt.figure(figsize=(8, 6))
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
    sales = [100, 120, 115, 140, 160, 150]
    plt.plot(months, sales, marker='o', color='#764ba2', linewidth=3)
    plt.title('Monthly Sales Performance', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Months', fontsize=12)
    plt.ylabel('Revenue ($)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    line_path = os.path.join(output_dir, 'line_chart.png')
    plt.savefig(line_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Line Chart at: {line_path}")

    # 3. Generate Scatter Plot
    plt.figure(figsize=(8, 6))
    x = [5, 10, 15, 20, 25, 30]
    y = [20, 35, 30, 50, 45, 60]
    plt.scatter(x, y, color='#ff007f', s=100, edgecolors='black')
    plt.title('Temperature vs Ice Cream Sales', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Temperature (C)', fontsize=12)
    plt.ylabel('Ice Cream Units Sold', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    scatter_path = os.path.join(output_dir, 'scatter_plot.png')
    plt.savefig(scatter_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Scatter Plot at: {scatter_path}")

    # 4. Generate Pie Chart
    plt.figure(figsize=(8, 6))
    labels = ['Product A', 'Product B', 'Product C', 'Product D']
    sizes = [35.0, 30.0, 20.0, 15.0]
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, shadow=False)
    plt.title('Market Share 2026', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="upper right")
    pie_path = os.path.join(output_dir, 'pie_chart.png')
    plt.savefig(pie_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Pie Chart at: {pie_path}")

    # 5. Generate Histogram
    plt.figure(figsize=(8, 6))
    random.seed(42)
    data = [random.gauss(100, 15) for _ in range(500)]
    plt.hist(data, bins=10, color='#ff9900', edgecolor='black', rwidth=1.0)
    plt.title('Patient Blood Pressure Distribution', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Blood Pressure Range', fontsize=12)
    plt.ylabel('Patient Count', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    hist_path = os.path.join(output_dir, 'histogram.png')
    plt.savefig(hist_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Histogram at: {hist_path}")

    # 6. Generate Box Plot
    plt.figure(figsize=(8, 6))
    random.seed(10)
    data_group1 = [random.gauss(100, 10) for _ in range(200)]
    data_group2 = [random.gauss(90, 20) for _ in range(200)]
    plt.boxplot([data_group1, data_group2], patch_artist=True)
    plt.xticks([1, 2], ['Group A', 'Group B'])
    plt.title('Quantile Analysis of Test Scores', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Scores', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    box_path = os.path.join(output_dir, 'box_plot.png')
    plt.savefig(box_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Generated sample Box Plot at: {box_path}")

def run_test_pipeline():
    """
    Runs the complete backend pipeline sequentially on the generated test files.
    """
    print("\n--- Running Test Pipeline validation ---")
    
    # Initialize engines
    preprocessor = ImagePreprocessor()
    detector = GraphDetector(model_path='models/best.pt')
    ocr_engine = OCREngine()
    rule_engine = RuleEngine()
    value_extractor = ValueExtractor()
    summary_generator = SummaryGenerator()
    
    test_files = ['bar_chart.png', 'line_chart.png', 'scatter_plot.png', 'pie_chart.png', 'histogram.png', 'box_plot.png']
    
    for filename in test_files:
        path = os.path.join('images', filename)
        if not os.path.exists(path):
            continue
            
        print(f"\nProcessing {filename}...")
        
        # 1. Preprocess
        preproc = preprocessor.run_full_pipeline(path)
        resized_img = preproc['resized']
        
        # 2. Detect
        detections = detector.detect(resized_img)
        
        # 3. OCR (runs first to extract text fields)
        ocr_res = ocr_engine.extract_graph_text(resized_img, detections, use_yolo=detector.use_yolo)
        
        # 4. Classify (uses contours + OCR text features)
        classification = rule_engine.classify_graph_type(
            preprocessed_data=preproc,
            ocr_results=ocr_res,
            detections=detections,
            use_yolo=detector.use_yolo
        )
        graph_type = classification['graph_type']
        print(f"Resulting classification: {graph_type} (conf: {classification['confidence']})")
        
        # 5. Extract Values
        val_res = value_extractor.extract_values(graph_type, detections, ocr_res, resized_img)
        
        # 6. Summary Report
        report = summary_generator.generate_report(graph_type, ocr_res, val_res)
        
        print(f"Title: {report['title']}")
        print(f"X-Axis: {report['x_axis_label']} | Y-Axis: {report['y_axis_label']}")
        print("Data Extracted:")
        for pt in val_res['data_points']:
            print(f"  {pt['label']} => {pt['value']}")
            
        # Draw and save visualization output
        det_img = utils.draw_detections(resized_img, detections)
        annotated_img = utils.draw_extracted_data(det_img, val_res['data_points'], graph_type)
        utils.save_output_image(annotated_img, f"annotated_{filename}")
        
    print("\n--- Pipeline validation complete. All annotated outputs saved to outputs/ ---")

if __name__ == "__main__":
    # Setup folders
    utils.create_directory_structure()
    # Create sample charts
    create_sample_graphs()
    # Execute full test pipeline run
    run_test_pipeline()
