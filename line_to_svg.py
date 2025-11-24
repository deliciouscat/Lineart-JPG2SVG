#!/usr/bin/env python3
"""
Line Art to SVG Converter
라인아트 이미지를 SVG 벡터 이미지로 변환하는 프로그램
"""

import cv2
import numpy as np
import svgwrite
from sklearn.cluster import DBSCAN
from scipy.interpolate import splprep, splev
import argparse
from pathlib import Path
import sys

class LineArtToSVG:
    def __init__(self, input_path, output_path=None):
        """
        라인아트를 SVG로 변환하는 클래스
        
        Args:
            input_path: 입력 이미지 경로
            output_path: 출력 SVG 경로 (None일 경우 자동 생성)
        """
        self.input_path = Path(input_path)
        if output_path is None:
            self.output_path = self.input_path.with_suffix('.svg')
        else:
            self.output_path = Path(output_path)
        
        # 파라미터 설정
        self.edge_threshold1 = 50
        self.edge_threshold2 = 150
        self.min_contour_area = 10
        self.epsilon_factor = 0.002
        self.smoothing_factor = 0.5
        
    def load_and_preprocess(self):
        """이미지 로드 및 전처리"""
        # 이미지 로드
        img = cv2.imread(str(self.input_path))
        if img is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {self.input_path}")
        
        # 그레이스케일 변환
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        # 노이즈 제거
        gray = cv2.medianBlur(gray, 3)
        
        # 이진화 (라인아트는 주로 흰 배경에 검은 선)
        # Otsu's thresholding 사용
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 선이 검은색이 되도록 반전 (필요시)
        if np.mean(binary) < 127:  # 대부분이 검은색이면 반전
            binary = cv2.bitwise_not(binary)
        
        # 모폴로지 연산으로 작은 노이즈 제거
        kernel = np.ones((2,2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return binary, img.shape[:2]
    
    def extract_contours(self, binary_image):
        """이진 이미지에서 컨투어 추출"""
        # 엣지 검출
        edges = cv2.Canny(binary_image, self.edge_threshold1, self.edge_threshold2)
        
        # 컨투어 찾기
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # 너무 작은 컨투어 필터링
        filtered_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                filtered_contours.append(contour)
        
        return filtered_contours
    
    def simplify_contour(self, contour):
        """컨투어 단순화 및 스무딩"""
        # Douglas-Peucker 알고리즘으로 점 개수 줄이기
        epsilon = self.epsilon_factor * cv2.arcLength(contour, True)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # 점이 너무 적으면 원본 사용
        if len(simplified) < 3:
            return contour
        
        # 스플라인 보간을 위한 점 추출
        points = simplified.reshape(-1, 2)
        
        # 폐곡선인지 확인
        is_closed = np.linalg.norm(points[0] - points[-1]) < 10
        
        try:
            if len(points) > 3:
                # B-spline 보간
                if is_closed:
                    # 폐곡선의 경우 마지막 점을 첫 점과 연결
                    points = np.vstack([points, points[0]])
                
                # 매개변수화
                tck, u = splprep([points[:, 0], points[:, 1]], 
                                s=self.smoothing_factor, 
                                per=is_closed)
                
                # 새로운 점 생성
                u_new = np.linspace(0, 1, len(points) * 2)
                smooth_points = splev(u_new, tck)
                
                return np.column_stack(smooth_points).astype(np.int32)
            else:
                return points
        except:
            # 보간 실패시 단순화된 버전 반환
            return simplified.reshape(-1, 2)
    
    def contour_to_svg_path(self, contour):
        """컨투어를 SVG path 문자열로 변환"""
        points = contour.reshape(-1, 2)
        
        if len(points) < 2:
            return ""
        
        # 시작점
        path_data = f"M {points[0][0]},{points[0][1]}"
        
        # 나머지 점들을 선으로 연결
        for i in range(1, len(points)):
            path_data += f" L {points[i][0]},{points[i][1]}"
        
        # 폐곡선인지 확인
        if np.linalg.norm(points[0] - points[-1]) < 10:
            path_data += " Z"
        
        return path_data
    
    def create_svg(self, contours, image_shape):
        """컨투어들을 SVG 파일로 변환"""
        height, width = image_shape
        
        # SVG 도큐먼트 생성
        dwg = svgwrite.Drawing(str(self.output_path), 
                               size=(f'{width}px', f'{height}px'),
                               viewBox=f'0 0 {width} {height}')
        
        # 흰색 배경 추가 (선택사항)
        dwg.add(dwg.rect(insert=(0, 0), size=(width, height), 
                         fill='white', fill_opacity=1))
        
        # 각 컨투어를 path로 추가
        for contour in contours:
            # 컨투어 단순화 및 스무딩
            smooth_contour = self.simplify_contour(contour)
            
            # SVG path 생성
            path_data = self.contour_to_svg_path(smooth_contour)
            
            if path_data:
                # path 요소 추가 (검은색 선, 채우기 없음)
                path = dwg.path(d=path_data, 
                              stroke='black', 
                              stroke_width=1.5,
                              fill='none',
                              stroke_linecap='round',
                              stroke_linejoin='round')
                dwg.add(path)
        
        # SVG 저장
        dwg.save()
        print(f"SVG 파일 저장 완료: {self.output_path}")
    
    def convert(self):
        """전체 변환 프로세스 실행"""
        try:
            print(f"이미지 로드 중: {self.input_path}")
            binary, image_shape = self.load_and_preprocess()
            
            print("컨투어 추출 중...")
            contours = self.extract_contours(binary)
            print(f"추출된 컨투어 수: {len(contours)}")
            
            print("SVG 생성 중...")
            self.create_svg(contours, image_shape)
            
            return True
            
        except Exception as e:
            print(f"변환 실패: {e}")
            return False
    
    def set_parameters(self, **kwargs):
        """파라미터 조정"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
                print(f"{key} = {value}로 설정")

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='라인아트 이미지를 SVG로 변환')
    parser.add_argument('input', type=str, help='입력 이미지 파일 경로')
    parser.add_argument('-o', '--output', type=str, default=None, 
                       help='출력 SVG 파일 경로 (기본값: 입력파일명.svg)')
    parser.add_argument('--threshold1', type=int, default=50,
                       help='Canny 엣지 검출 낮은 임계값 (기본값: 50)')
    parser.add_argument('--threshold2', type=int, default=150,
                       help='Canny 엣지 검출 높은 임계값 (기본값: 150)')
    parser.add_argument('--min-area', type=int, default=10,
                       help='최소 컨투어 면적 (기본값: 10)')
    parser.add_argument('--epsilon', type=float, default=0.002,
                       help='컨투어 단순화 계수 (기본값: 0.002)')
    parser.add_argument('--smoothing', type=float, default=0.5,
                       help='스플라인 스무딩 계수 (기본값: 0.5)')
    
    args = parser.parse_args()
    
    # 변환기 생성
    converter = LineArtToSVG(args.input, args.output)
    
    # 파라미터 설정
    converter.set_parameters(
        edge_threshold1=args.threshold1,
        edge_threshold2=args.threshold2,
        min_contour_area=args.min_area,
        epsilon_factor=args.epsilon,
        smoothing_factor=args.smoothing
    )
    
    # 변환 실행
    success = converter.convert()
    
    if success:
        print("\n✅ 변환 완료!")
        print(f"출력 파일: {converter.output_path}")
    else:
        print("\n❌ 변환 실패")
        sys.exit(1)

if __name__ == "__main__":
    # 스크립트 직접 실행시
    if len(sys.argv) > 1:
        main()
    else:
        # 테스트용 예제
        print("사용법: python line_to_svg.py <입력이미지경로> [-o <출력SVG경로>]")
        print("\n예제:")
        print("  python line_to_svg.py drawing.png")
        print("  python line_to_svg.py sketch.jpg -o output.svg")
        print("  python line_to_svg.py art.png --threshold1 30 --threshold2 100")
