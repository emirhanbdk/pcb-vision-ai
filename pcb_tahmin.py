import os
import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

CLASS_NAMES = [
    'battery','button','buzzer','capacitor','clock','connector',
    'diode','display','fuse','heatsink','ic','inductor','led',
    'pads','pins','potentiometer','relay','resistor','switch',
    'transducer','transformer','transistor'
]

# Tek goruntude calistirilacak en fazla dilim sayisi (asiri CPU/GPU yukunu onler)
MAX_SLICES = 400

# Turkce karakterli yollar icin guvenli okuma
def safe_imread(path):
    try:
        img_np = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Hata: Dosya okunamadi {path}: {e}")
        return None

# Turkce karakterli yollar icin guvenli yazma
def safe_imwrite(path, img):
    try:
        ext = Path(path).suffix
        is_success, im_buf_arr = cv2.imencode(ext, img)
        if is_success:
            im_buf_arr.tofile(str(path))
            return True
        return False
    except Exception as e:
        print(f"Hata: Dosya yazilamadi {path}: {e}")
        return False

# Dilimleme koordinatlarini hesapla
def get_slices(image_shape, slice_size=512, overlap_ratio=0.25):
    """
    Goruntu boyutlarina gore cakismali dilimleme pencerelerini hesaplar.
    """
    H, W = image_shape[:2]
    if slice_size < 32:
        raise ValueError("slice_size en az 32 olmali.")
    if not 0.0 <= overlap_ratio < 0.95:
        raise ValueError("overlap_ratio 0 ile 0.95 arasinda olmali.")
    step = max(1, int(slice_size * (1 - overlap_ratio)))

    y_offsets = []
    y = 0
    while y < H:
        if y + slice_size > H:
            y_offsets.append(max(0, H - slice_size))
            break
        y_offsets.append(y)
        y += step
        
    x_offsets = []
    x = 0
    while x < W:
        if x + slice_size > W:
            x_offsets.append(max(0, W - slice_size))
            break
        x_offsets.append(x)
        x += step
        
    if not y_offsets: y_offsets = [0]
    if not x_offsets: x_offsets = [0]
    
    y_offsets = list(dict.fromkeys(y_offsets))
    x_offsets = list(dict.fromkeys(x_offsets))
    
    slices = []
    for y_off in y_offsets:
        for x_off in x_offsets:
            w_slice = min(slice_size, W - x_off)
            h_slice = min(slice_size, H - y_off)
            slices.append((x_off, y_off, w_slice, h_slice))
            
    return slices

# Sınıf bazlı NMS (Class-Wise NMS)
def multiclass_nms(boxes, scores, class_ids, iou_threshold=0.5, device='cpu'):
    """
    Sinif bazli Non-Maximum Suppression uygular.
    """
    if len(boxes) == 0:
        return []
    
    boxes_tensor = torch.tensor(boxes, dtype=torch.float32, device=device)
    scores_tensor = torch.tensor(scores, dtype=torch.float32, device=device)
    class_tensor = torch.tensor(class_ids, dtype=torch.long, device=device)
    
    max_coordinate = boxes_tensor.max()
    offsets = class_tensor * (max_coordinate + 1)
    boxes_for_nms = boxes_tensor + offsets[:, None]
    
    keep_indices = torchvision.ops.nms(boxes_for_nms, scores_tensor, iou_threshold)
    return keep_indices.cpu().tolist()

# Dilimleme yoluyla tahmin (SAHI)
def sliced_inference(model, image, slice_size=512, overlap_ratio=0.25, conf_threshold=0.25, nms_threshold=0.5, imgsz=512, device=0):
    """
    SAHI yontemiyle goruntuyu dilimleyerek tahmin yurutur.
    """
    H, W = image.shape[:2]
    all_boxes = []
    all_scores = []
    all_classes = []
    
    # Cozunurluge gore dilim boyutunu ayarla
    if slice_size == 512:
        if W > 4000:
            slice_size = 2048
        elif W > 2000:
            slice_size = 1024

    # Dilim sayisini tahminden once kontrol et
    slices = get_slices(image.shape, slice_size, overlap_ratio)
    if len(slices) > MAX_SLICES:
        raise ValueError(
            f"Dilim sayisi cok yuksek ({len(slices)} > {MAX_SLICES}). "
            "Dilim boyutunu buyutun veya cakisma oranini dusurun."
        )

    # 1. Tum goruntu uzerinde tahmin (buyuk nesneler icin)
    full_results = model.predict(
        image, 
        conf=conf_threshold, 
        verbose=False, 
        device=device,
        imgsz=imgsz
    )[0]
    
    if len(full_results.boxes) > 0:
        xyxy = full_results.boxes.xyxy.cpu().numpy()
        conf = full_results.boxes.conf.cpu().numpy()
        cls_ids = full_results.boxes.cls.cpu().numpy().astype(int)
        
        for i in range(len(xyxy)):
            all_boxes.append(list(xyxy[i]))
            all_scores.append(conf[i])
            all_classes.append(cls_ids[i])

    # 2. Dilimler uzerinde tahmin (kucuk nesneler icin)
    for x_off, y_off, w, h in slices:
        if w == W and h == H:
            continue
            
        crop = image[y_off:y_off+h, x_off:x_off+w]
        
        results = model.predict(
            crop, 
            conf=conf_threshold, 
            verbose=False, 
            device=device,
            imgsz=imgsz
        )[0]
        
        boxes = results.boxes
        if len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            
            for i in range(len(xyxy)):
                x1 = xyxy[i, 0] + x_off
                y1 = xyxy[i, 1] + y_off
                x2 = xyxy[i, 2] + x_off
                y2 = xyxy[i, 3] + y_off
                
                all_boxes.append([x1, y1, x2, y2])
                all_scores.append(conf[i])
                all_classes.append(cls_ids[i])
                
    # 3. NMS ile cakismalari temizle
    keep_indices = multiclass_nms(all_boxes, all_scores, all_classes, nms_threshold, device=device)
    
    final_predictions = []
    for idx in keep_indices:
        final_predictions.append({
            'box': all_boxes[idx],
            'score': all_scores[idx],
            'class_id': all_classes[idx]
        })
        
    return final_predictions

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    
    unionArea = boxAArea + boxBArea - interArea
    if unionArea == 0:
        return 0.0
    return interArea / unionArea

def evaluate_predictions(gt_by_img, pred_by_img, iou_threshold=0.5):
    """
    Precision, Recall ve AP@50 metriklerini hesaplar.
    """
    ap_by_class = {}
    p_by_class = {}
    r_by_class = {}
    
    for class_id in range(22):
        all_class_gts = 0
        all_class_preds = []
        
        for img_name in gt_by_img.keys():
            gts = [gt for gt in gt_by_img[img_name] if gt['class_id'] == class_id]
            preds = [pred for pred in pred_by_img.get(img_name, []) if pred['class_id'] == class_id]
            
            all_class_gts += len(gts)
            preds = sorted(preds, key=lambda x: x['score'], reverse=True)
            matched_gts = set()
            
            for pred in preds:
                pred_box = pred['box']
                best_iou = -1
                best_gt_idx = -1
                
                for idx, gt in enumerate(gts):
                    if idx in matched_gts:
                        continue
                    iou = calculate_iou(pred_box, gt['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx
                        
                if best_iou >= iou_threshold:
                    matched_gts.add(best_gt_idx)
                    all_class_preds.append((pred['score'], 1))
                else:
                    all_class_preds.append((pred['score'], 0))
                    
        if all_class_gts == 0:
            continue
            
        if not all_class_preds:
            ap_by_class[class_id] = 0.0
            p_by_class[class_id] = 0.0
            r_by_class[class_id] = 0.0
            continue
            
        all_class_preds = sorted(all_class_preds, key=lambda x: x[0], reverse=True)
        
        tps = np.array([x[1] for x in all_class_preds])
        fps = np.array([1 - x[1] for x in all_class_preds])
        
        cum_tps = np.cumsum(tps)
        cum_fps = np.cumsum(fps)
        
        precisions = cum_tps / (cum_tps + cum_fps)
        recalls = cum_tps / all_class_gts
        
        # AP50 hesaplaması
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
            
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
        
        ap_by_class[class_id] = ap
        p_by_class[class_id] = precisions[-1] if len(precisions) > 0 else 0.0
        r_by_class[class_id] = recalls[-1] if len(recalls) > 0 else 0.0
        
    return ap_by_class, p_by_class, r_by_class

def run_batch_eval(model, slice_size, overlap_ratio, conf_threshold, nms_threshold, imgsz, device):
    """
    Test seti uzerinde toplu tahminleme ve metrik olcumu yapar.
    """
    # Veri seti konumu: PCB_DATASET_ROOT ortam degiskeni ile verilir,
    # verilmezse betigin yanindaki pcb-detection klasoru kullanilir.
    PROJECT_ROOT = Path(os.environ.get("PCB_DATASET_ROOT", Path(__file__).parent / "pcb-detection"))
    test_images_dir = PROJECT_ROOT / "test" / "images"
    test_labels_dir = PROJECT_ROOT / "test" / "labels"

    if not test_images_dir.is_dir():
        print(f"Hata: test klasoru bulunamadi: {test_images_dir}")
        print("PCB_DATASET_ROOT ortam degiskenini veri seti klasorune ayarlayin.")
        return

    img_files = [p for p in test_images_dir.iterdir() if p.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    if not img_files:
        print("Test klasorunde resim bulunamadi!")
        return
        
    print(f"\nEvaluating test dataset ({len(img_files)} images)...")
    
    gt_by_img = {}
    pred_by_img = {}
    
    for idx, img_path in enumerate(img_files):
        img_name = img_path.name
        label_path = test_labels_dir / f"{img_path.stem}.txt"
        
        img = safe_imread(img_path)
        if img is None:
            continue
            
        H, W = img.shape[:2]
        
        gts = []
        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        cls_id = int(parts[0])
                        xc, yc, w_norm, h_norm = map(float, parts[1:])
                        x1 = (xc - w_norm/2) * W
                        y1 = (yc - h_norm/2) * H
                        x2 = (xc + w_norm/2) * W
                        y2 = (yc + h_norm/2) * H
                        gts.append({'class_id': cls_id, 'box': [x1, y1, x2, y2]})
        gt_by_img[img_name] = gts
        
        preds = sliced_inference(
            model=model,
            image=img,
            slice_size=slice_size,
            overlap_ratio=overlap_ratio,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            imgsz=imgsz,
            device=device
        )
        pred_by_img[img_name] = preds
        
        if (idx+1) % 20 == 0 or (idx+1) == len(img_files):
            print(f"  Processed {idx+1}/{len(img_files)}...")
            
    ap_by_class, p_by_class, r_by_class = evaluate_predictions(gt_by_img, pred_by_img, iou_threshold=0.5)
    
    print("\n" + "="*70)
    print("      SLICING INFERENCE (SAHI) EVALUASYON RAPORU")
    print("="*70)
    
    valid_aps = [ap for ap in ap_by_class.values()]
    mean_ap50 = np.mean(valid_aps) if valid_aps else 0.0
    
    print(f"Genel mAP@50 (Slicing): {mean_ap50*100:.2f}%")
    print("-" * 70)
    print(f" {'SINIF':<16} | {'PRECISION':>10} | {'RECALL':>10} | {'mAP50':>10}")
    print("-" * 70)
    
    for c_id in range(22):
        name = CLASS_NAMES[c_id]
        if c_id in ap_by_class:
            ap = ap_by_class[c_id] * 100
            p = p_by_class[c_id] * 100
            r = r_by_class[c_id] * 100
            print(f" {name:<16} | {p:>9.2f}% | {r:>9.2f}% | {ap:>9.2f}%")
        else:
            print(f" {name:<16} | {'N/A':>9} | {'N/A':>9} | {'N/A':>9}")
    print("="*70)
    return mean_ap50

def run_single_inference(model, image_path, output_path, slice_size, overlap_ratio, conf_threshold, nms_threshold, imgsz, device):
    """
    Tek goruntu uzerinde tahmin yapip sonucu gorsellestirir.
    """
    img = safe_imread(image_path)
    if img is None:
        return
        
    preds = sliced_inference(
        model=model,
        image=img,
        slice_size=slice_size,
        overlap_ratio=overlap_ratio,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        imgsz=imgsz,
        device=device
    )
    
    draw_img = img.copy()
    for pred in preds:
        x1, y1, x2, y2 = map(int, pred['box'])
        score = pred['score']
        cls_id = pred['class_id']
        name = CLASS_NAMES[cls_id]
        
        color = (0, 255, 0)
        if name in ['button', 'potentiometer', 'fuse', 'clock']:
            color = (0, 165, 255)
            
        cv2.rectangle(draw_img, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {score:.2f}"
        
        (w_txt, h_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(draw_img, (x1, y1 - h_txt - 4), (x1 + w_txt, y1), color, -1)
        cv2.putText(draw_img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
    os.makedirs(output_path.parent, exist_ok=True)
    if safe_imwrite(output_path, draw_img):
        print(f"Visualized result saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="PCB Tespiti icin YOLOv8 Dilimlenmis Tahmin (SAHI) betigi")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--slice-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", type=str, default="0")
    
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    model_path = Path(args.model) if args.model else script_dir / "best.pt"

    if not model_path.exists():
        print(f"Hata: model dosyasi bulunamadi: {model_path}")
        print("Model yolunu --model ile verin (varsayilan: betigin yanindaki best.pt).")
        sys.exit(1)

    # Gorsellestirilmis tahminler betigin yanindaki tahmin_sonuclari/ klasorune yazilir
    output_dir = script_dir / "tahmin_sonuclari"

    device_val = args.device
    if device_val == "cpu":
        device = "cpu"
    else:
        device = int(device_val) if torch.cuda.is_available() else "cpu"
        
    model = YOLO(str(model_path))
    
    if args.eval:
        run_batch_eval(model, args.slice_size, args.overlap, args.conf, args.nms, args.imgsz, device)
    elif args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"Hata: goruntu bulunamadi: {img_path}")
            sys.exit(1)
        output_path = output_dir / f"tahmin_{img_path.name}"
        run_single_inference(model, img_path, output_path, args.slice_size, args.overlap, args.conf, args.nms, args.imgsz, device)
    else:
        sample_dir = script_dir / "sample_images"
        sample_imgs = sorted(p for p in sample_dir.glob("*") if p.suffix.lower() in ['.png', '.jpg', '.jpeg'])
        if not sample_imgs:
            print("Kullanim: --image <goruntu> veya --eval (PCB_DATASET_ROOT ile)")
            sys.exit(1)
        sample_img = sample_imgs[0]
        output_path = output_dir / f"tahmin_{sample_img.name}"
        run_single_inference(model, sample_img, output_path, args.slice_size, args.overlap, args.conf, args.nms, args.imgsz, device)

if __name__ == '__main__':
    main()
