interface Props {
  text: string;
}

export default function UserBubble({ text }: Props) {
  return (
    <div className="flex justify-end">
      <div className="bg-zinc-800 border border-zinc-700 text-white rounded-2xl rounded-tr-sm px-4 py-3 max-w-[75%] text-sm whitespace-pre-wrap">
        {text}
      </div>
    </div>
  );
}
