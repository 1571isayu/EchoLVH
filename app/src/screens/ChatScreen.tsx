import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Keyboard, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { AnalyzeResult, askAI } from '../api';
import { HistoryItem } from '../storage';
import { color, font, radius, space } from '../theme';
import { Header } from '../ui';

type Msg = { role: 'user' | 'ai'; text: string };

// AI 偶爾會用 Markdown（**粗體**、* 條列），聊天泡泡不支援，轉成純文字
function plain(t: string): string {
  return t
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/^\s*[*-]\s+/gm, '• ')
    .replace(/^#+\s*/gm, '');
}

// 依這次的結果給建議問題（與後端 /chat/suggestions 同樣的邏輯）
function suggestionsFor(r: AnalyzeResult): string[] {
  const out: string[] = [];
  if (r.thick_walls?.length) out.push('心壁變厚常見的原因有哪些？', '回診時可以問醫師什麼？');
  if (r.rwt_increased) out.push('RWT 偏高代表什麼？');
  if (r.scale_source === 'estimated') out.push('為什麼公分數值只能參考？');
  if (!r.lvh_suspected) out.push('這個結果算正常嗎？');
  out.push('什麼是心室中隔？', '醫生通常會再做哪些檢查？');
  return Array.from(new Set(out)).slice(0, 4);
}

export default function ChatScreen({ item, onBack }: { item: HistoryItem; onBack: () => void }) {
  const [msgs, setMsgs] = useState<Msg[]>([
    { role: 'ai', text: '你好！我看過這次的量測結果和報告了，可以幫你解釋數字的意思、常見原因，或回診時可以問醫師什麼。也可以接著追問喔。' },
  ]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const scroller = useRef<ScrollView>(null);
  const suggestions = suggestionsFor(item.result);
  const insets = useSafeAreaInsets();
  const [kb, setKb] = useState(0);

  // 跟著鍵盤實際高度把輸入列往上推（KeyboardAvoidingView 包在 SafeAreaView 裡時，iPhone 上會算錯）
  useEffect(() => {
    const showEvt = Platform.OS === 'ios' ? 'keyboardWillShow' : 'keyboardDidShow';
    const hideEvt = Platform.OS === 'ios' ? 'keyboardWillHide' : 'keyboardDidHide';
    const a = Keyboard.addListener(showEvt, (e) => {
      setKb(e.endCoordinates.height);
      setTimeout(() => scroller.current?.scrollToEnd({ animated: true }), 80);
    });
    const b = Keyboard.addListener(hideEvt, () => setKb(0));
    return () => { a.remove(); b.remove(); };
  }, []);
  // Android 系統本身會縮小畫面（adjustResize），只有 iOS 需要手動補
  const kbPad = Platform.OS === 'ios' ? Math.max(0, kb - insets.bottom) : 0;

  const send = async (q: string) => {
    const question = q.trim();
    if (!question || busy) return;
    setInput('');
    const history = msgs.slice(1);          // 去掉開頭的招呼語，帶著之前的對話送出
    setMsgs((m) => [...m, { role: 'user', text: question }]);
    setBusy(true);
    try {
      const r = await askAI(question, item.result, history);
      setMsgs((m) => [...m, { role: 'ai', text: r.answer }]);
    } catch (e: any) {
      setMsgs((m) => [...m, { role: 'ai', text: `抱歉，暫時無法回答：${e.message}` }]);
    } finally {
      setBusy(false);
      setTimeout(() => scroller.current?.scrollToEnd({ animated: true }), 50);
    }
  };

  return (
    <View style={{ flex: 1, paddingBottom: kbPad }}>
      <Header title="問 AI" onBack={onBack} />
      <ScrollView ref={scroller} contentContainerStyle={{ padding: space(4), gap: space(3) }}
        onContentSizeChange={() => scroller.current?.scrollToEnd({ animated: true })}>
        {msgs.map((m, i) => (
          <View key={i} style={[s.bubble, m.role === 'user' ? s.user : s.ai]}>
            <Text style={[font.body, m.role === 'user' && { color: '#fff' }]} selectable>{m.role === 'ai' ? plain(m.text) : m.text}</Text>
          </View>
        ))}
        {busy && (
          <View style={[s.bubble, s.ai, { flexDirection: 'row', alignItems: 'center', gap: space(2) }]}>
            <ActivityIndicator color={color.primary} />
            <Text style={font.small}>AI 正在整理回答，約需幾秒…</Text>
          </View>
        )}
        {msgs.length === 1 && (
          <View style={{ flexDirection: 'row', flexWrap: 'wrap', gap: space(2), marginTop: space(2) }}>
            {suggestions.map((q) => (
              <Pressable key={q} onPress={() => send(q)} style={s.chip}><Text style={s.chipText}>{q}</Text></Pressable>
            ))}
          </View>
        )}
        <Text style={[font.small, { textAlign: 'center' }]}>AI 回答僅供衛教參考，不能取代醫師診斷。</Text>
      </ScrollView>
      <View style={s.bar}>
        <TextInput value={input} onChangeText={setInput} placeholder="輸入你的問題…" style={s.input}
          onSubmitEditing={() => send(input)} returnKeyType="send" editable={!busy} />
        <Pressable onPress={() => send(input)} disabled={busy || !input.trim()}
          style={[s.send, (busy || !input.trim()) && { opacity: 0.4 }]} accessibilityRole="button" accessibilityLabel="送出">
          <Text style={{ color: '#fff', fontWeight: '700' }}>送出</Text>
        </Pressable>
      </View>
    </View>
  );
}

const s = StyleSheet.create({
  bubble: { maxWidth: '85%', padding: space(3), borderRadius: radius.md },
  ai: { alignSelf: 'flex-start', backgroundColor: color.surface, borderWidth: 1, borderColor: color.line },
  user: { alignSelf: 'flex-end', backgroundColor: color.primary },
  chip: { borderWidth: 1, borderColor: color.primary, borderRadius: 999, paddingHorizontal: space(3), paddingVertical: space(2) },
  chipText: { color: color.primary, fontWeight: '600', fontSize: 14 },
  bar: { flexDirection: 'row', gap: space(2), padding: space(3), borderTopWidth: 1, borderColor: color.line, backgroundColor: color.surface },
  input: { flex: 1, borderWidth: 1, borderColor: color.line, borderRadius: radius.md, paddingHorizontal: space(3), fontSize: 15, minHeight: 44, backgroundColor: color.bg, color: color.ink },
  send: { backgroundColor: color.primary, borderRadius: radius.md, paddingHorizontal: space(4), justifyContent: 'center' },
});
