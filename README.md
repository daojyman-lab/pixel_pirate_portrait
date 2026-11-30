# Pixel Pirate Portrait

원피스 스타일 128×128 픽셀 Mii 생성기.

얼굴·눈·코·입·헤어·모자·수염·흉터·안경·귀·귀걸이 파츠를 조합해 도트 초상화를 만들고, 현상수배서 모드와 PNG 저장, 해적단 타일 시트, 커스텀 파츠 그리기를 지원합니다.

## 실행

`index.html` 파일 하나로 동작합니다. 브라우저로 열거나 GitHub Pages로 배포하면 됩니다.

## 파츠 수정본 배포

1. **현재 파츠 수정** 또는 **직접 그리기**에서 작업한 뒤 파츠를 저장합니다.
2. **메뉴 → 배포용 index.html 저장**을 눌러 저장된 파츠가 포함된 HTML을 다운로드합니다.
3. 다운로드한 파일로 저장소의 `index.html`을 교체한 뒤 커밋하고 푸시합니다.

```powershell
git add -- index.html
git commit -m "Update portrait parts"
git push origin main
```
