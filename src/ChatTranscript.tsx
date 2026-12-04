import { memo } from "react";
import { MessageSquare } from "lucide-react";
import { ChatMath } from "./ChatMath";
import { InferenceView, RequestMetrics, type Inference } from "./InferenceView";
import { mediaWords, words, type Language } from "./i18n";

export type MediaKind = "image" | "audio" | "video";
export type Attachment = { id: string; kind: MediaKind };
export type Message = { role: string; content: string; inference?: Inference; attachments?: Attachment[] };

const ChatMessage = memo(function ChatMessage({ message, language }: { message: Message; language: Language }) {
  const { role, content, attachments, inference } = message;
  const assistant = role === "assistant";
  const waiting = !attachments?.length && (!inference || inference.metrics.status === "running");
  return (
    <article className={"message " + role}>
      <div className="message-author">{role === "user" ? words[language].you : "Soliton"}</div>
      {assistant && <InferenceView value={inference} language={language} />}
      {attachments?.map(asset => (
        <span className="media-chip" key={asset.id}>{mediaWords[language][asset.kind]}</span>
      ))}
      {content ? <ChatMath content={content} language={language} /> : waiting && <p>…</p>}
      {assistant && inference && <RequestMetrics value={inference.metrics} language={language} />}
    </article>
  );
});

export const ChatTranscript = memo(function ChatTranscript({ messages, language }: { messages: Message[]; language: Language }) {
  if (!messages.length) {
    return <div className="empty"><MessageSquare /><p>{words[language].empty}</p></div>;
  }
  return messages.map((message, index) => <ChatMessage key={index} message={message} language={language} />);
});
