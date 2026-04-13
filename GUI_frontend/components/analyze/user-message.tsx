export function UserMessage({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[600px] rounded-xl rounded-br-sm bg-primary/10 px-4 py-3 text-sm text-foreground dark:bg-primary/15">
        {content}
      </div>
    </div>
  );
}
