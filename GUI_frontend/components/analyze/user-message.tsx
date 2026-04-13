export function UserMessage({ content }: { content: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[600px] rounded-2xl rounded-br-sm bg-neutral-100 px-4 py-3 text-sm text-neutral-800 dark:bg-neutral-800 dark:text-neutral-200">
        {content}
      </div>
    </div>
  );
}
