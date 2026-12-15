import { memo } from "react";
import { FileSearch, MessageSquare } from "lucide-react";
import { ChatMath } from "./ChatMath";
import { InferenceView, RequestMetrics, type Inference } from "./InferenceView";
import { mediaWords, words, type Language } from "./i18n";
import { photonContextModel, photonFileRecordPrefix, PhotonOriginal, revisionWords, type PhotonRevisions } from "./PhotonRevisions";

export type MediaKind = "image" | "audio" | "video";
export type Attachment = { id: string; kind: MediaKind };
export type Message = { role: string; content: string; inference?: Inference; attachments?: Attachment[] };

const evidenceWords = {
  en: { open: "View source evidence", revision: "Revision", request: "Original request" },
  ja: { open: "根拠を見る", revision: "版", request: "元のリクエスト" },
  zh: { open: "查看原文依据", revision: "版本", request: "原始请求" },
};

function photonQuestion(content: string) {
  try {
    const input = JSON.parse(content);
    if (typeof input?.question === "string" && typeof input.record === "string" && Array.isArray(input.sources)) {
      return input.question;
    }
  } catch {
    // Plain messages keep their original rendering.
  }
  return null;
}

const ChatMessage = memo(function ChatMessage({ message, language, photonRequest, conversationId, revisions }: {
  message: Message; language: Language; photonRequest: boolean; conversationId?: string; revisions?: PhotonRevisions;
}) {
  const { role, content, attachments, inference } = message;
  const assistant = role === "assistant";
  const waiting = !attachments?.length && (!inference || inference.metrics.status === "running");
  const spans = assistant ? inference?.photonEvidence : undefined;
  const source = spans?.[0];
  const fileSource = source?.record.startsWith(photonFileRecordPrefix) === true;
  const evidence = !fileSource || source?.record === revisions?.id ? spans : undefined;
  const labels = evidenceWords[language];
  const question = photonRequest && role === "user" ? photonQuestion(content) : null;
  return (
    <article className={"message " + role}>
      <div className="message-author">{role === "user" ? words[language].you : "Soliton"}</div>
      {assistant && <InferenceView value={inference} language={language} />}
      {attachments?.map(asset => (
        <span className="media-chip" key={asset.id}>{mediaWords[language][asset.kind]}</span>
      ))}
      {content ? <ChatMath content={question ?? content} language={language} /> : waiting && <p>…</p>}
      {question !== null && (
        <details className="message-evidence">
          <summary>{labels.request}</summary>
          <pre>{content}</pre>
        </details>
      )}
      {evidence?.length ? (
        <details className="message-evidence">
          <summary><FileSearch size={14} aria-hidden="true" />{labels.open}</summary>
          <figure>
            <figcaption>{fileSource
              ? <><bdi>{revisions?.files[evidence[0].revision - 1]?.name}</bdi> · {revisionWords[language].roles[evidence[0].revision - 1]}</>
              : <><bdi>{evidence[0].record}</bdi> · {labels.revision} {evidence[0].revision}</>}</figcaption>
            {evidence.map(span => (
              <blockquote key={`${span.sha256}:${span.startByte}:${span.endByte}`}>{span.excerpt}</blockquote>
            ))}
          </figure>
          {fileSource && conversationId
            ? <PhotonOriginal key={source?.record} conversationId={conversationId} ranges={evidence} language={language} />
            : null}
        </details>
      ) : null}
      {assistant && inference && <RequestMetrics value={inference.metrics} language={language} />}
    </article>
  );
});

export const ChatTranscript = memo(function ChatTranscript({ messages, language, conversationId, revisions }: {
  messages: Message[]; language: Language; conversationId?: string; revisions?: PhotonRevisions;
}) {
  if (!messages.length) {
    return <div className="empty"><MessageSquare /><p>{words[language].empty}</p></div>;
  }
  return messages.map((message, index) => (
    <ChatMessage key={index} message={message} language={language}
      conversationId={conversationId} revisions={revisions}
      photonRequest={message.role === "user" && messages[index + 1]?.inference?.metrics.model === photonContextModel} />
  ));
});
