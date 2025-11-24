#!/usr/bin/env python3
"""
Advanced Line Art to SVG Converter using Potrace
Potrace를 활용한 고품질 라인아트 SVG 변환기
"""

import cv2
import numpy as np
import subprocess
import tempfile
from pathlib import Path
import os
import argparse
import sys

class AdvancedLineToSVG:
    def __init__(self, input_path, output_path=None):
        """
        고급 라인아트 SVG 변환기
        
        Args:
            input_path: 입력 이미지 경로
            output_path: 출력 SVG 경로
        """
        self.input_path = Path(input_path)
        if output_path is None:
            self.output_path = self.input_path.with_suffix('.svg')
        else:
            self.output_path = Path(output_path)
        
        # 전처리 파라미터
        self.blur_size = 3
        self.threshold_type = 'otsu'  # 'otsu', 'adaptive', 'fixed'
        self.fixed_threshold = 128
        self.adaptive_block_size = 11
        self.adaptive_c = 2
        
        # Potrace 파라미터
        self.potrace_turdsize = 2  # 제거할 작은 점의 크기
        self.potrace_turnpolicy = 'minority'  # black, white, right, left, minority, majority, random
        self.potrace_alphamax = 1.0  # 곡선의 부드러움 (0-1.334)
        self.potrace_opticurve = True  # 곡선 최적화
        self.potrace_opttolerance = 0.2  # 최적화 허용 오차
        
    def check_potrace(self):
        """Potrace 설치 확인"""
        try:
            result = subprocess.run(['potrace', '--version'], 
                                  capture_output=True, text=True)
            return True
        except FileNotFoundError:
            return False
    
    def install_potrace(self):
        """Potrace 자동 설치 시도"""
        print("Potrace가 설치되어 있지 않습니다. 설치를 시도합니다...")
        try:
            # Ubuntu/Debian
            subprocess.run(['sudo', 'apt-get', 'update'], check=False)
            subprocess.run(['sudo', 'apt-get', 'install', '-y', 'potrace'], check=True)
            print("Potrace 설치 완료!")
            return True
        except:
            try:
                # 사용자 권한으로 시도
                subprocess.run(['apt-get', 'update'], check=False)
                subprocess.run(['apt-get', 'install', '-y', 'potrace'], check=True)
                print("Potrace 설치 완료!")
                return True
            except:
                print("Potrace 자동 설치 실패. 수동으로 설치해주세요:")
                print("  Ubuntu/Debian: sudo apt-get install potrace")
                print("  Mac: brew install potrace")
                print("  Windows: https://potrace.sourceforge.net/#downloading")
                return False
    
    def preprocess_image(self):
        """이미지 전처리 및 이진화"""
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
        if self.blur_size > 0:
            gray = cv2.medianBlur(gray, self.blur_size)
        
        # 이진화
        if self.threshold_type == 'otsu':
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif self.threshold_type == 'adaptive':
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, self.adaptive_block_size, 
                                         self.adaptive_c)
        else:  # fixed
            _, binary = cv2.threshold(gray, self.fixed_threshold, 255, cv2.THRESH_BINARY)
        
        # Potrace는 흰색 배경에 검은색 선을 기대
        # 현재 이미지가 검은 배경에 흰 선인지 확인
        white_pixels = np.sum(binary == 255)
        black_pixels = np.sum(binary == 0)
        
        if white_pixels < black_pixels:  # 흰 선이 더 적으면 (검은 배경)
            binary = cv2.bitwise_not(binary)
        
        return binary
    
    def convert_with_potrace(self, binary_image):
        """Potrace를 사용한 벡터화"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 임시 BMP 파일로 저장 (Potrace는 BMP 입력을 선호)
            temp_bmp = Path(tmpdir) / "temp.bmp"
            temp_svg = Path(tmpdir) / "temp.svg"
            
            # BMP로 저장
            cv2.imwrite(str(temp_bmp), binary_image)
            
            # Potrace 명령어 구성
            cmd = [
                'potrace',
                str(temp_bmp),
                '-s',  # SVG 출력
                '-o', str(temp_svg),
                '--turdsize', str(self.potrace_turdsize),
                '--turnpolicy', self.potrace_turnpolicy,
                '--alphamax', str(self.potrace_alphamax),
            ]
            
            if self.potrace_opticurve:
                cmd.extend(['-O', str(self.potrace_opttolerance)])
            
            # Potrace 실행
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise RuntimeError(f"Potrace 실행 실패: {result.stderr}")
            
            # SVG 파일 읽기 및 최적화
            with open(temp_svg, 'r') as f:
                svg_content = f.read()
            
            # SVG 최적화 (선 스타일 조정)
            svg_content = self.optimize_svg(svg_content)
            
            # 최종 파일 저장
            with open(self.output_path, 'w') as f:
                f.write(svg_content)
    
    def optimize_svg(self, svg_content):
        """SVG 내용 최적화"""
        # stroke 스타일 추가 (potrace는 기본적으로 fill만 생성)
        # 라인아트의 경우 stroke가 더 적합할 수 있음
        
        # viewBox 크기 조정 (필요시)
        # 이 부분은 입력 이미지 크기에 맞게 조정 가능
        
        return svg_content
    
    def convert(self):
        """전체 변환 프로세스"""
        # Potrace 확인 및 설치
        if not self.check_potrace():
            if not self.install_potrace():
                print("\n대체 방법: pypotrace 라이브러리 사용")
                return self.convert_with_pypotrace()
        
        try:
            print(f"이미지 전처리 중: {self.input_path}")
            binary = self.preprocess_image()
            
            print("Potrace로 벡터화 중...")
            self.convert_with_potrace(binary)
            
            print(f"✅ SVG 변환 완료: {self.output_path}")
            return True
            
        except Exception as e:
            print(f"❌ 변환 실패: {e}")
            return False
    
    def convert_with_pypotrace(self):
        """pypotrace 라이브러리를 사용한 대체 변환"""
        try:
            import potrace
        except ImportError:
            print("pypotrace를 설치합니다...")
            subprocess.run([sys.executable, '-m', 'pip', 'install', 
                          'pypotrace', 'numpy', '--break-system-packages'], check=True)
            import potrace
        
        try:
            # 이미지 전처리
            binary = self.preprocess_image()
            
            # 비트맵 생성 (pypotrace용)
            bitmap = potrace.Bitmap(binary)
            
            # 경로 추출
            path = bitmap.trace(
                turdsize=self.potrace_turdsize,
                turnpolicy=self.potrace_turnpolicy,
                alphamax=self.potrace_alphamax,
                opticurve=int(self.potrace_opticurve),
                opttolerance=self.potrace_opttolerance
            )
            
            # SVG 생성
            with open(self.output_path, 'w') as f:
                f.write(self.path_to_svg(path, binary.shape))
            
            print(f"✅ SVG 변환 완료 (pypotrace): {self.output_path}")
            return True
            
        except Exception as e:
            print(f"❌ pypotrace 변환 실패: {e}")
            return False
    
    def path_to_svg(self, path, shape):
        """pypotrace path를 SVG로 변환"""
        height, width = shape
        svg = f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">\n'
        svg += '<g fill="none" stroke="black" stroke-width="1">\n'
        
        for curve in path:
            svg += '<path d="'
            for segment in curve.segments:
                if segment.is_corner:
                    svg += f'L {segment.c.x},{segment.c.y} '
                else:
                    svg += f'C {segment.c1.x},{segment.c1.y} '
                    svg += f'{segment.c2.x},{segment.c2.y} '
                    svg += f'{segment.c.x},{segment.c.y} '
            svg += 'Z"/>\n'
        
        svg += '</g>\n</svg>'
        return svg

def main():
    parser = argparse.ArgumentParser(description='고품질 라인아트 SVG 변환 (Potrace 사용)')
    parser.add_argument('input', type=str, help='입력 이미지 파일')
    parser.add_argument('-o', '--output', type=str, help='출력 SVG 파일')
    parser.add_argument('--threshold', type=str, default='otsu',
                       choices=['otsu', 'adaptive', 'fixed'],
                       help='이진화 방법 (기본: otsu)')
    parser.add_argument('--blur', type=int, default=3,
                       help='블러 크기 (0=비활성화, 기본: 3)')
    parser.add_argument('--turdsize', type=int, default=2,
                       help='제거할 작은 점 크기 (기본: 2)')
    parser.add_argument('--alphamax', type=float, default=1.0,
                       help='곡선 부드러움 0-1.334 (기본: 1.0)')
    
    args = parser.parse_args()
    
    converter = AdvancedLineToSVG(args.input, args.output)
    converter.threshold_type = args.threshold
    converter.blur_size = args.blur
    converter.potrace_turdsize = args.turdsize
    converter.potrace_alphamax = args.alphamax
    
    converter.convert()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        print("사용법: python advanced_line_to_svg.py <입력이미지> [-o <출력.svg>]")
        print("\n옵션:")
        print("  --threshold {otsu,adaptive,fixed}  이진화 방법")
        print("  --blur N                           블러 크기")
        print("  --turdsize N                       노이즈 제거 크기")
        print("  --alphamax F                       곡선 부드러움")
